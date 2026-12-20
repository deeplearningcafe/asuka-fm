import math
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any


def edm_flow_step(
    sample: torch.Tensor,
    model_output: torch.Tensor,
    t: torch.Tensor,
    dt: float,
    gamma: float = 0.0025,
    noise_scale: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    EDM-style stochastic flow matching step (Algorithm 1 in FDFO).
    Integrates forward t in [0, 1] where t=0 is noise and t=1 is clean data.
    Overshoots towards clean data, then injects noise scaled to target time.
    """
    sample_f32 = sample.float()
    v_f32 = model_output.float()

    if isinstance(t, torch.Tensor):
        t_val = t.view(-1, *([1] * (sample.ndim - 1))).float()
    else:
        t_val = float(t)

    t_next = t_val + dt

    # Deterministic step if gamma is zero or at terminal boundary
    if gamma <= 0.0 or (
        isinstance(t_next, torch.Tensor) and t_next.min() >= 1.0 - 1e-5
    ):
        next_sample = sample_f32 + v_f32 * dt
        return next_sample.to(sample.dtype)

    # Overshoot target time
    t_tilde = ((1.0 + gamma) * t_next) / (1.0 + gamma * t_next)
    dt_overshoot = t_tilde - t_val

    overshoot_sample = sample_f32 + v_f32 * dt_overshoot

    # Marginal scaling and noise re-injection at t_next
    t_paper = 1.0 - t_tilde
    denom = gamma * t_paper + 1.0
    scale = 1.0 / denom
    noise_std = noise_scale * t_paper * math.sqrt(gamma * gamma + 2.0 * gamma) / denom

    eps = torch.randn(
        sample.shape,
        generator=generator,
        device=sample.device,
        dtype=torch.float32,
    )
    next_sample = scale * overshoot_sample + noise_std * eps
    return next_sample.to(sample.dtype)


# from https://github.com/yifan123/flow_grpo/blob/main/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py#L11
def cps_step_with_logprob(
    sample: torch.Tensor,
    model_output: torch.Tensor,
    t: torch.Tensor,
    dt: float,
    noise_level: float = 0.7,
    prev_sample: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coefficients-Preserving Sampling (CPS) step for Flow Matching.

    Interpolates deterministically along probability flow while preserving
    exact schedule variance when injecting stochasticity.
    Convention: t=0 is pure noise, t=1 is clean data; dt > 0 integrates
    forward towards clean data.
    """
    sample_f32 = sample.float()
    v_f32 = model_output.float()
    prev_f32 = prev_sample.float() if prev_sample is not None else None

    if isinstance(t, torch.Tensor):
        t_val = t.view(-1, *([1] * (sample.ndim - 1))).float()
    else:
        t_val = float(t)

    t_next = t_val + dt
    sigma_curr = 1.0 - t_val
    sigma_next = (1.0 - t_next).clamp(min=0.0)
    alpha_next = t_next.clamp(max=1.0)

    # Predicted clean data (x1) and noise (x0) from velocity v = x1 - x0
    pred_x1 = sample_f32 + sigma_curr * v_f32
    pred_x0 = sample_f32 - t_val * v_f32

    # CPS angle: eta in [0, 1] maps to [0, pi / 2]
    angle = float(noise_level) * (math.pi / 2.0)
    cos_theta = math.cos(angle)
    sin_theta = math.sin(angle)

    # Transition mean: linear blend of predicted data and noise
    prev_mean = alpha_next * pred_x1 + sigma_next * cos_theta * pred_x0
    std_dev_step = sigma_next * sin_theta

    if prev_f32 is None:
        if sin_theta > 1e-5 and std_dev_step.max() > 1e-6:
            eps = torch.randn(
                sample_f32.shape,
                generator=generator,
                device=sample_f32.device,
                dtype=torch.float32,
            )
            prev_sample_out = prev_mean + std_dev_step * eps
        else:
            prev_sample_out = prev_mean
    else:
        prev_sample_out = prev_f32

    # Gaussian log-probability density calculation
    variance = (std_dev_step**2).clamp(min=1e-7)
    diff_sq = (prev_sample_out.detach() - prev_mean) ** 2
    log_prob = (
        -0.5 * diff_sq / variance
        - torch.log(std_dev_step.clamp(min=1e-5))
        - 0.5 * math.log(2.0 * math.pi)
    )

    dim_indices = tuple(range(1, log_prob.ndim))
    log_prob = log_prob.mean(dim=dim_indices)

    return (
        prev_sample_out.to(sample.dtype),
        log_prob,
        prev_mean.to(sample.dtype),
        std_dev_step,
    )


def sde_step_with_logprob(
    sample: torch.Tensor,
    model_output: torch.Tensor,
    t: torch.Tensor,
    dt: float,
    noise_level: float = 0.7,
    prev_sample: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Reverse SDE step for Flow Matching with RatioNorm metadata."""
    sample_f32 = sample.float()
    model_f32 = model_output.float()
    prev_f32 = prev_sample.float() if prev_sample is not None else None

    if isinstance(t, torch.Tensor):
        t_val = t.view(-1, *([1] * (sample.ndim - 1))).float()
    else:
        t_val = float(t)

    sigma = 1.0 - t_val

    # At t=0 (sigma=1), 1 - sigma is 0.
    denom_1_minus_sigma = torch.where(
        sigma >= 1.0 - 1e-5,
        torch.tensor(dt, device=sample.device, dtype=torch.float32),
        (1.0 - sigma).clamp(min=dt),
    )

    sigma_safe = sigma.clamp(min=dt)

    std_dev_t = torch.sqrt(sigma / denom_1_minus_sigma) * noise_level
    sqrt_dt = math.sqrt(dt)
    std_dev_step = std_dev_t * sqrt_dt

    decay_factor = 1.0 - ((std_dev_t**2) / (2.0 * sigma_safe)) * dt
    drift_factor = 1.0 + (std_dev_t**2) * (1.0 - sigma) / (2.0 * sigma_safe)
    prev_mean = sample_f32 * decay_factor + model_f32 * drift_factor * dt

    if prev_f32 is None:
        noise = torch.randn(
            model_f32.shape,
            generator=generator,
            device=model_f32.device,
            dtype=torch.float32,
        )
        prev_sample_out = prev_mean + std_dev_step * noise
    else:
        prev_sample_out = prev_f32

    # Transition log-probability under N(prev_mean, std_dev_step^2 * I)
    variance = (std_dev_step**2).clamp(min=1e-8)
    log_prob = (
        -0.5 * ((prev_sample_out.detach() - prev_mean) ** 2) / variance
        - torch.log(std_dev_step.clamp(min=1e-8))
        - 0.5 * math.log(2.0 * math.pi)
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))

    return (
        prev_sample_out.to(sample.dtype),
        log_prob,
        prev_mean.to(sample.dtype),
        std_dev_step,
        std_dev_t,
        sqrt_dt,
    )


class FlowGRPOObjective(nn.Module):
    """
    Flow-GRPO policy gradient loss with PPO clipping and optional KL loss.
    """

    def __init__(
        self,
        clip_range: float = 0.2,
        adv_clip_max: float = 5.0,
        beta: float = 0.0,
        noise_level: float = 0.7,
        sde_type: str = "sde",
        use_unet_mult: bool = True,
        rationorm: bool = False,
        use_vkl: bool = False,
        train_cfg: bool = False,
        cfg_scale: float = 1.0,
    ):
        super().__init__()
        self.clip_range = float(clip_range)
        self.adv_clip_max = float(adv_clip_max)
        self.beta = float(beta)
        self.noise_level = float(noise_level)
        self.sde_type = str(sde_type).lower()
        self.use_unet_mult = use_unet_mult
        self.rationorm = rationorm
        self.use_vkl = use_vkl
        self.cfg_scale = float(cfg_scale)
        self.train_cfg = train_cfg or (self.cfg_scale > 1.0)

    def forward(
        self,
        model: nn.Module,
        latents: torch.Tensor,
        next_latents: torch.Tensor,
        timesteps: torch.Tensor,
        dt: float,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        condition: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pos_map: Optional[torch.Tensor] = None,
        ref_model: Optional[nn.Module] = None,
        old_prev_mean: Optional[torch.Tensor] = None,
        uncond_condition: Optional[torch.Tensor] = None,
        uncond_attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        t_model = timesteps * 1000.0 if self.use_unet_mult else timesteps

        use_cfg = (self.train_cfg or self.cfg_scale > 1.0) and (
            uncond_condition is not None or (condition.shape[0] == 2 * latents.shape[0])
        )

        t_model = timesteps * 1000.0 if self.use_unet_mult else timesteps

        # Dual-pass CFG forward pass matching rollout evaluation
        if use_cfg:
            if uncond_condition is not None:
                combined_cond = torch.cat([uncond_condition, condition], dim=0)
                combined_mask = (
                    torch.cat([uncond_attention_mask, attention_mask], dim=0)
                    if (
                        attention_mask is not None and uncond_attention_mask is not None
                    )
                    else None
                )
            else:
                combined_cond = condition
                combined_mask = attention_mask

            x_in = torch.cat([latents] * 2, dim=0)
            t_in = torch.cat([t_model] * 2, dim=0)
            model_kwargs = {
                "encoder_hidden_states": combined_cond,
                "attention_mask": combined_mask,
            }
            if pos_map is not None:
                model_kwargs["pos_map"] = torch.cat([pos_map] * 2, dim=0)

            out = model(x_in, t_in, **model_kwargs)
            v_uncond, v_cond = out.chunk(2, dim=0)
            v_pred = v_uncond + self.cfg_scale * (v_cond - v_uncond)
        else:
            model_kwargs = {
                "encoder_hidden_states": condition,
                "attention_mask": attention_mask,
            }
            if pos_map is not None:
                model_kwargs["pos_map"] = pos_map
            v_pred = model(latents, t_model, **model_kwargs)

        if self.sde_type == "cps":
            _, log_prob, prev_mean, std_dev_step = cps_step_with_logprob(
                sample=latents,
                model_output=v_pred,
                t=timesteps,
                dt=dt,
                noise_level=self.noise_level,
                prev_sample=next_latents,
            )
            sqrt_dt = math.sqrt(dt)
        else:
            (
                _,
                log_prob,
                prev_mean,
                std_dev_step,
                _,
                sqrt_dt,
            ) = sde_step_with_logprob(
                sample=latents,
                model_output=v_pred,
                t=timesteps,
                dt=dt,
                noise_level=self.noise_level,
                prev_sample=next_latents,
            )

        adv = torch.clamp(advantages, -self.adv_clip_max, self.adv_clip_max)

        # GRPO-Guard RatioNorm to correct mean bias and equalize variance
        if self.rationorm and old_prev_mean is not None:
            sigma_step_mean = std_dev_step.mean()
            dim_indices = tuple(range(1, log_prob.ndim))
            diff_mean_sq = (prev_mean - old_prev_mean).pow(2).mean(dim=dim_indices)
            ratio_mean_bias = diff_mean_sq / (2.0 * (sigma_step_mean**2 + 1e-8))
            norm_scale = sigma_step_mean.clamp(min=1e-4)
            ratio = torch.exp((log_prob - old_log_probs + ratio_mean_bias) * norm_scale)
        else:
            ratio = torch.exp(log_prob - old_log_probs)

        unclipped_loss = -adv * ratio
        clipped_loss = -adv * torch.clamp(
            ratio, 1.0 - self.clip_range, 1.0 + self.clip_range
        )
        policy_loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss))

        # Gradient Reweighting
        if self.rationorm and self.sde_type != "cps":
            policy_loss = policy_loss / (sqrt_dt**2)

        # Reference Model Regularization (v-KL prevents low-noise division)
        kl_loss = torch.tensor(0.0, device=latents.device)
        if self.beta > 0.0 and ref_model is not None:
            with torch.no_grad():
                if use_cfg:
                    ref_out = ref_model(x_in, t_in, **model_kwargs)
                    v_ref_u, v_ref_c = ref_out.chunk(2, dim=0)
                    v_ref = v_ref_u + self.cfg_scale * (v_ref_c - v_ref_u)
                else:
                    v_ref = ref_model(latents, t_model, **model_kwargs)

            if self.use_vkl:
                kl_loss = 0.5 * torch.mean((v_pred - v_ref) ** 2)
            else:
                var = (std_dev_step**2).clamp(min=1e-4)
                kl = ((prev_mean - next_latents) ** 2) / (2.0 * var)
                kl_loss = kl.mean()
            total_loss = policy_loss + self.beta * kl_loss
        else:
            total_loss = policy_loss

        with torch.no_grad():
            approx_kl = 0.5 * torch.mean((log_prob - old_log_probs) ** 2)
            clipfrac = torch.mean((torch.abs(ratio - 1.0) > self.clip_range).float())
            metrics = {
                "loss": total_loss.detach(),
                "policy_loss": policy_loss.detach(),
                "kl_loss": kl_loss.detach(),
                "approx_kl": approx_kl.detach(),
                "clipfrac": clipfrac.detach(),
                "ratio_mean": ratio.mean().detach(),
                "adv_mean": adv.mean().detach(),
            }

        return total_loss, metrics


class FDFOObjective(nn.Module):
    """
    Finite Difference Flow Optimization (FDFO) Objective.
    Directs intermediate flow velocities toward higher-reward paired endpoints,
    decoupling flow updates from intermediate Brownian noise.
    """

    def __init__(
        self,
        clip_range: float = 0.03,
        beta: float = 0.0,
        clip_type: str = "spo",
        use_unet_mult: bool = True,
        train_cfg: bool = False,
        cfg_scale: float = 1.0,
    ):
        super().__init__()
        self.clip_range = float(clip_range)
        self.beta = float(beta)
        self.clip_type = str(clip_type).lower()
        self.use_unet_mult = use_unet_mult
        self.cfg_scale = float(cfg_scale)
        self.train_cfg = train_cfg or (self.cfg_scale > 1.0)

    def forward(
        self,
        model: nn.Module,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor,
        advantages: torch.Tensor,
        ref_velocities: torch.Tensor,
        delta_x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pos_map: Optional[torch.Tensor] = None,
        ref_model: Optional[nn.Module] = None,
        uncond_condition: Optional[torch.Tensor] = None,
        uncond_attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        t_model = timesteps * 1000.0 if self.use_unet_mult else timesteps

        use_cfg = (self.train_cfg or self.cfg_scale > 1.0) and (
            uncond_condition is not None or (condition.shape[0] == 2 * latents.shape[0])
        )

        if use_cfg:
            if uncond_condition is not None:
                combined_cond = torch.cat([uncond_condition, condition], dim=0)
                combined_mask = (
                    torch.cat([uncond_attention_mask, attention_mask], dim=0)
                    if (
                        attention_mask is not None and uncond_attention_mask is not None
                    )
                    else None
                )
            else:
                combined_cond = condition
                combined_mask = attention_mask

            x_in = torch.cat([latents] * 2, dim=0)
            t_in = torch.cat([t_model] * 2, dim=0)
            model_kwargs = {
                "encoder_hidden_states": combined_cond,
                "attention_mask": combined_mask,
            }
            if pos_map is not None:
                model_kwargs["pos_map"] = torch.cat([pos_map] * 2, dim=0)

            out = model(x_in, t_in, **model_kwargs)
            v_uncond, v_cond = out.chunk(2, dim=0)
            v_pred = v_uncond + self.cfg_scale * (v_cond - v_uncond)
        else:
            model_kwargs = {
                "encoder_hidden_states": condition,
                "attention_mask": attention_mask,
            }
            if pos_map is not None:
                model_kwargs["pos_map"] = pos_map
            v_pred = model(latents, t_model, **model_kwargs)

        # Latent MSE surrogate ratio: mean across spatial & channel dims
        # Forward integration: v_target pulls towards positive delta_x
        # v_target = (ref_velocities.float() + delta_x.float()).detach()
        # ps_loss = -((v_pred.float() - v_target) ** 2).mean(dim=dim_indices)
        # ps_loss_ref = -(delta_x.float() ** 2).mean(dim=dim_indices)

        # log_ratio = torch.clamp(ps_loss - ps_loss_ref, min=-1.0, max=1.0)
        # Compute ps_loss - ps_loss_ref directly via dv = v_pred - v_ref
        # to avoid catastrophic cancellation when delta_x norm is large:
        # -(dv - dx)^2 - (-dx^2) = 2 * dv * dx - dv^2
        dim_indices = tuple(range(1, v_pred.ndim))
        dv = v_pred.float() - ref_velocities.float()
        dx = delta_x.float()
        log_ratio = (2.0 * dv * dx - dv * dv).mean(dim=dim_indices)
        ratio = torch.exp(log_ratio)
        d_r = advantages.float()

        if self.clip_type == "spo":
            # Simple Policy Optimization (SPO) surrogate objective
            penalty = (d_r.abs() / (2.0 * self.clip_range)) * ((ratio - 1.0) ** 2)
            policy_loss = -(d_r * ratio) + penalty
        else:
            # Proximal Policy Optimization (PPO) clipping
            unclipped_loss = -d_r * ratio
            clipped_ratio = torch.clamp(
                ratio, 1.0 - self.clip_range, 1.0 + self.clip_range
            )
            clipped_loss = -d_r * clipped_ratio
            policy_loss = torch.maximum(unclipped_loss, clipped_loss)

        total_policy_loss = torch.mean(policy_loss)

        kl_loss = torch.tensor(0.0, device=latents.device)
        if self.beta > 0.0 and ref_model is not None:
            with torch.no_grad():
                if use_cfg:
                    ref_out = ref_model(x_in, t_in, **model_kwargs)
                    v_ref_u, v_ref_c = ref_out.chunk(2, dim=0)
                    v_ref_pred = v_ref_u + self.cfg_scale * (v_ref_c - v_ref_u)
                else:
                    v_ref_pred = ref_model(latents, t_model, **model_kwargs)

            kl_loss = 0.5 * torch.mean((v_pred.float() - v_ref_pred.float()) ** 2)
            total_loss = total_policy_loss + self.beta * kl_loss
        else:
            total_loss = total_policy_loss

        with torch.no_grad():
            clipfrac = torch.mean((torch.abs(ratio - 1.0) > self.clip_range).float())
            approx_kl = 0.5 * torch.mean(log_ratio**2)
            metrics = {
                "loss": total_loss.detach(),
                "policy_loss": total_policy_loss.detach(),
                "kl_loss": kl_loss.detach(),
                "approx_kl": approx_kl.detach(),
                "clipfrac": clipfrac.detach(),
                "ratio_mean": ratio.mean().detach(),
                "adv_mean": d_r.mean().detach(),
            }

        return total_loss, metrics
