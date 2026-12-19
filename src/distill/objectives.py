import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.diffusion.schedules import BaseSchedule


class TDMObjective(nn.Module):
    """
    Trajectory Distribution Matching (TDM) objective for Flow Matching,
    with optional Decoupled-DMD re-noising schedule.
    """

    def __init__(
        self,
        schedule: BaseSchedule,
        prediction_target: str = "v",
        noise_scale: float = 1.0,
        use_unet_mult: bool = False,
        cfg_scale: float = 4.5,
        dm_weight: float = 1.0,
        use_huber: bool = True,
        huber_c: Optional[float] = None,
        use_dmd_norm: bool = False,
        decoupled_schedule: bool = False,
        use_separate: bool = True,
        use_randmid: bool = False,
        tau_min: float = 0.02,
        tau_max: float = 0.98,
        compile_losses: bool = False,
    ):
        super().__init__()
        self.schedule = schedule
        self.prediction_target = prediction_target
        self.noise_scale = float(noise_scale)
        self.use_unet_mult = use_unet_mult
        self.cfg_scale = float(cfg_scale)
        self.dm_weight = float(dm_weight)
        self.use_huber = use_huber
        self.huber_c = huber_c
        self.use_dmd_norm = use_dmd_norm
        self.decoupled_schedule = decoupled_schedule
        self.use_separate = use_separate
        self.use_randmid = use_randmid
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)

        # Compile pure-tensor math only (never double-wrap compiled models)
        if compile_losses and hasattr(torch, "compile"):
            self._fake_loss_fn = torch.compile(self._compute_fake_loss_math)
            self._gen_loss_fn = torch.compile(self._compute_gen_loss_math)
        else:
            self._fake_loss_fn = self._compute_fake_loss_math
            self._gen_loss_fn = self._compute_gen_loss_math

    def _solve_linear_system(
        self,
        pred: torch.Tensor,
        z_t: torch.Tensor,
        alpha: torch.Tensor,
        sigma: torch.Tensor,
        d_alpha: torch.Tensor,
        d_sigma: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solves linear system to convert model output to (x, eps, v)."""
        alpha_safe = alpha.clamp(min=1e-5)
        sigma_safe = sigma.clamp(min=1e-4 * self.noise_scale)
        det = alpha * d_sigma - sigma * d_alpha
        det_safe = torch.where(
            det.abs() < 1e-5,
            1e-5 * torch.sign(det + 1e-35),
            det,
        )

        if self.prediction_target == "x":
            x_pred = pred
            eps_pred = (z_t - alpha * x_pred) / sigma_safe
            v_pred = d_alpha * x_pred + d_sigma * eps_pred
        elif self.prediction_target == "eps":
            eps_pred = pred
            x_pred = (z_t - sigma * eps_pred) / alpha_safe
            v_pred = d_alpha * x_pred + d_sigma * eps_pred
        elif self.prediction_target == "v":
            v_pred = pred
            x_pred = (d_sigma * z_t - sigma * v_pred) / det_safe
            eps_pred = (alpha * v_pred - d_alpha * z_t) / det_safe
        else:
            raise ValueError(f"Unknown prediction target: {self.prediction_target}")

        return x_pred, eps_pred, v_pred

    def _add_noise(
        self,
        samples: torch.Tensor,
        noise: torch.Tensor,
        t_curr: torch.Tensor,
        t_target: torch.Tensor,
    ) -> torch.Tensor:
        """Diffuses samples from cleaner t_curr to noisier t_target."""
        t_curr_view = t_curr.view(-1, *([1] * (samples.ndim - 1)))
        alpha_curr, sigma_curr, _, _ = self.schedule.get_coefficients(t_curr_view)
        t_next_view = t_target.view(-1, *([1] * (samples.ndim - 1)))
        alpha_next, sigma_next, _, _ = self.schedule.get_coefficients(t_next_view)
        if self.noise_scale != 1.0:
            sigma_curr = sigma_curr * self.noise_scale
            sigma_next = sigma_next * self.noise_scale

        ratio = alpha_next / alpha_curr.clamp(min=1e-5)
        beta_sq = (sigma_next**2 - (ratio * sigma_curr) ** 2).clamp(min=0.0)
        out = ratio * samples.float() + torch.sqrt(beta_sq) * noise.float()
        return out.to(samples.dtype)

    def _mixed_noise(
        self,
        model_eps: torch.Tensor,
        rand_noise: torch.Tensor,
        t_curr: torch.Tensor,
        t_target: torch.Tensor,
    ) -> torch.Tensor:
        """Computes effective noise at t_target for importance weighting."""
        t_curr_view = t_curr.view(-1, *([1] * (model_eps.ndim - 1)))
        alpha_curr, sigma_curr, _, _ = self.schedule.get_coefficients(t_curr_view)
        t_next_view = t_target.view(-1, *([1] * (model_eps.ndim - 1)))
        alpha_next, sigma_next, _, _ = self.schedule.get_coefficients(t_next_view)
        if self.noise_scale != 1.0:
            sigma_curr = sigma_curr * self.noise_scale
            sigma_next = sigma_next * self.noise_scale

        ratio = alpha_next / alpha_curr.clamp(min=1e-5)
        beta_sq = (sigma_next**2 - (ratio * sigma_curr) ** 2).clamp(min=0.0)
        mixed = ratio * sigma_curr * model_eps.float() + (
            torch.sqrt(beta_sq) * rand_noise.float()
        )
        return mixed / sigma_next.clamp(min=1e-5)

    def _predict_x_eps(
        self,
        model: nn.Module,
        z_t: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pos_map: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_input = t * 1000.0 if self.use_unet_mult else t
        kwargs: Dict[str, torch.Tensor] = {
            "encoder_hidden_states": condition,
            "attention_mask": attention_mask,
        }
        if pos_map is not None:
            kwargs["pos_map"] = pos_map
        model_output = model(z_t, t_input, **kwargs)

        t_view = t.view(-1, *([1] * (z_t.ndim - 1)))
        alpha, sigma, d_alpha, d_sigma = self.schedule.get_coefficients(t_view)
        if self.noise_scale != 1.0:
            sigma = sigma * self.noise_scale
            d_sigma = d_sigma * self.noise_scale

        x_pred, eps_pred, _ = self._solve_linear_system(
            model_output, z_t, alpha, sigma, d_alpha, d_sigma
        )
        return x_pred, eps_pred

    @torch.no_grad()
    def _prepare_query_states(
        self,
        x_student: torch.Tensor,
        eps_student: torch.Tensor,
        t_start: torch.Tensor,
        t_end: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Builds re-noised query samples and importance weights."""
        bsz = x_student.shape[0]
        device = x_student.device

        if self.decoupled_schedule:
            # Decoupled DMD: DM spans [0, 1], CA focuses on tau > t_start
            u_dm = torch.rand(bsz, device=device)
            tau_dm = self.tau_min + (self.tau_max - self.tau_min) * u_dm

            low_ca = t_start.clamp(min=self.tau_min, max=self.tau_max - 1e-3)
            u_ca = torch.rand(bsz, device=device)
            tau_ca = low_ca + (self.tau_max - low_ca) * u_ca

            # Unit Gaussian; noise_scale is already applied to sigma below
            eps_dm = torch.randn_like(x_student)
            eps_ca = torch.randn_like(x_student)

            t_dm_view = tau_dm.view(-1, *([1] * (x_student.ndim - 1)))
            alpha_dm, sigma_dm, _, _ = self.schedule.get_coefficients(t_dm_view)
            t_ca_view = tau_ca.view(-1, *([1] * (x_student.ndim - 1)))
            alpha_ca, sigma_ca, _, _ = self.schedule.get_coefficients(t_ca_view)
            if self.noise_scale != 1.0:
                sigma_dm = sigma_dm * self.noise_scale
                sigma_ca = sigma_ca * self.noise_scale

            x_dm = (alpha_dm * x_student.float() + sigma_dm * eps_dm.float()).to(
                x_student.dtype
            )
            x_ca = (alpha_ca * x_student.float() + sigma_ca * eps_ca.float()).to(
                x_student.dtype
            )
            is_weight = torch.ones(bsz, device=device, dtype=torch.float32)
            return x_dm, tau_dm, x_ca, tau_ca, is_weight

        margin = 0.02
        if self.use_randmid:
            low_mid = (t_start + margin).clamp(max=t_end)
            t_mid = low_mid + (t_end - low_mid) * torch.rand(bsz, device=device)
        else:
            t_mid = t_end

        t_mid_view = t_mid.view(-1, *([1] * (x_student.ndim - 1)))
        alpha_mid, sigma_mid, _, _ = self.schedule.get_coefficients(t_mid_view)
        if self.noise_scale != 1.0:
            sigma_mid = sigma_mid * self.noise_scale

        x_mid_ode = (
            alpha_mid * x_student.float() + sigma_mid * eps_student.float()
        ).to(x_student.dtype)

        if self.use_separate:
            low_tau = t_start.clamp(min=self.tau_min)
        else:
            low_tau = torch.full_like(t_start, self.tau_min)

        high_tau = t_mid.clamp(max=self.tau_max)
        low_tau = torch.minimum(low_tau, high_tau)
        tau = low_tau + (high_tau - low_tau) * torch.rand(bsz, device=device)

        rand_noise = torch.randn_like(x_mid_ode)
        x_tau = self._add_noise(x_mid_ode, rand_noise, t_mid, tau)
        # eps_student from _solve_linear_system is already unit-variance
        mixed = self._mixed_noise(eps_student, rand_noise, t_mid, tau)
        dim_idx = tuple(range(1, mixed.ndim))
        log_weight = -0.5 * (
            mixed.float().pow(2).mean(dim=dim_idx)
            - rand_noise.float().pow(2).mean(dim=dim_idx)
        )
        is_weight = torch.exp(log_weight)
        return x_tau, tau, x_tau, tau, is_weight

    def _compute_fake_loss_math(
        self,
        x_fake: torch.Tensor,
        x_student: torch.Tensor,
        alpha_tau: torch.Tensor,
        sigma_tau: torch.Tensor,
        is_weight: torch.Tensor,
    ) -> torch.Tensor:
        snr = (alpha_tau / sigma_tau.clamp(min=1e-4)) ** 2
        snr = snr.clamp(max=5.0).view(-1)
        dim_idx = tuple(range(1, x_fake.ndim))
        mse = F.mse_loss(x_fake.float(), x_student.float(), reduction="none").mean(
            dim=dim_idx
        )
        return (mse * snr * is_weight).mean()

    def _compute_gen_loss_math(
        self,
        x_pred: torch.Tensor,
        coop_samples: torch.Tensor,
        x_real_cfg: torch.Tensor,
    ) -> torch.Tensor:
        diff = x_pred.float() - coop_samples.detach().float()
        if self.use_huber:
            num_elements = x_pred[0].numel()
            huber_const = (
                self.huber_c
                if self.huber_c is not None
                else 0.00054 * math.sqrt(num_elements)
            )
            loss_map = torch.sqrt(diff * diff + huber_const * huber_const) - huber_const
        else:
            loss_map = diff * diff

        if self.use_dmd_norm:
            dim_idx = tuple(range(1, x_pred.ndim))
            norm_factor = (
                torch.abs(x_pred.detach().float() - x_real_cfg.float())
                .mean(dim=dim_idx, keepdim=True)
                .clamp(min=1e-5)
            )
            loss_map = loss_map / norm_factor

        return loss_map.mean()

    def fake_loss(
        self,
        fake_model: nn.Module,
        student_model: nn.Module,
        z_in: torch.Tensor,
        t_start: torch.Tensor,
        t_end: torch.Tensor,
        condition: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pos_map: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Trains the auxiliary fake score model to track the student."""
        with torch.no_grad():
            x_student, eps_student = self._predict_x_eps(
                student_model,
                z_in,
                t_start,
                condition,
                attention_mask=attention_mask,
                pos_map=pos_map,
            )
            x_tau, tau, _, _, is_weight = self._prepare_query_states(
                x_student, eps_student, t_start, t_end
            )

        x_fake, _ = self._predict_x_eps(
            fake_model,
            x_tau,
            tau,
            condition,
            attention_mask=attention_mask,
            pos_map=pos_map,
        )

        t_view = tau.view(-1, *([1] * (x_fake.ndim - 1)))
        alpha_tau, sigma_tau, _, _ = self.schedule.get_coefficients(t_view)
        if self.noise_scale != 1.0:
            sigma_tau = sigma_tau * self.noise_scale

        loss = self._fake_loss_fn(x_fake, x_student, alpha_tau, sigma_tau, is_weight)
        metrics = {
            "fake_loss": loss.detach(),
            "is_weight": is_weight.mean().detach(),
        }
        return loss, metrics

    def generator_loss(
        self,
        student_model: nn.Module,
        teacher_model: nn.Module,
        fake_model: nn.Module,
        z_in: torch.Tensor,
        t_start: torch.Tensor,
        t_end: torch.Tensor,
        condition: torch.Tensor,
        uncond_condition: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        uncond_attention_mask: Optional[torch.Tensor] = None,
        pos_map: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Computes TDM / Decoupled-DMD loss for the student generator."""
        x_pred, eps_pred = self._predict_x_eps(
            student_model,
            z_in,
            t_start,
            condition,
            attention_mask=attention_mask,
            pos_map=pos_map,
        )

        with torch.no_grad():
            x_dm, tau_dm, x_ca, tau_ca, _ = self._prepare_query_states(
                x_pred.detach(), eps_pred.detach(), t_start, t_end
            )

            x_fake_dm, _ = self._predict_x_eps(
                fake_model,
                x_dm,
                tau_dm,
                condition,
                attention_mask=attention_mask,
                pos_map=pos_map,
            )

            comb_cond = torch.cat([uncond_condition, condition], dim=0)
            comb_mask = None
            if attention_mask is not None and uncond_attention_mask is not None:
                comb_mask = torch.cat([uncond_attention_mask, attention_mask], dim=0)
            comb_pos = (
                torch.cat([pos_map, pos_map], dim=0) if pos_map is not None else None
            )

            x_ca_in = torch.cat([x_ca, x_ca], dim=0)
            t_ca_in = torch.cat([tau_ca, tau_ca], dim=0)
            x_ca_both, _ = self._predict_x_eps(
                teacher_model,
                x_ca_in,
                t_ca_in,
                comb_cond,
                attention_mask=comb_mask,
                pos_map=comb_pos,
            )
            x_real_uncond_ca, x_real_ca = x_ca_both.chunk(2, dim=0)

            if self.decoupled_schedule:
                x_real_dm, _ = self._predict_x_eps(
                    teacher_model,
                    x_dm,
                    tau_dm,
                    condition,
                    attention_mask=attention_mask,
                    pos_map=pos_map,
                )
            else:
                x_real_dm = x_real_ca

            dm_delta = x_real_dm - x_fake_dm
            ca_delta = (self.cfg_scale - 1.0) * (x_real_ca - x_real_uncond_ca)
            coop_samples = x_pred.detach() + self.dm_weight * dm_delta + ca_delta
            x_real_cfg = x_real_dm + ca_delta

        loss = self._gen_loss_fn(x_pred, coop_samples, x_real_cfg)

        with torch.no_grad():
            metrics = {
                "loss": loss.detach(),
                "dm_norm": dm_delta.float().abs().mean().detach(),
                "ca_norm": ca_delta.float().abs().mean().detach(),
            }

        return loss, metrics
