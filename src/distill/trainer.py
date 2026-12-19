import contextlib
import copy
import gc
import json
import logging
import os
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as default
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
import wandb

from src.diffusion.sampling import compute_inference_pos_map, generate_samples
from src.distill.objectives import TDMObjective
from src.models.factory import create_distill_optim, create_scheduler
from src.trainer import Trainer
from src.utils.checkpointing import save_checkpoint
from src.utils.logging import (
    init_hfapi,
    init_wandb,
    is_wandb_initialized,
    log_image,
    log_metrics,
)


def _unwrap_module(model: torch.nn.Module) -> torch.nn.Module:
    """Unwraps DDP and torch.compile wrappers to access base module."""
    base = model.module if hasattr(model, "module") else model
    if hasattr(base, "_orig_mod"):
        base = base._orig_mod
    return base


def _disable_sprint_dropping(model: torch.nn.Module) -> None:
    """Disables SPRINT token and CFG path dropping for distillation."""
    base = _unwrap_module(model)
    if hasattr(base, "drop_ratio"):
        base.drop_ratio = 0.0
    if hasattr(base, "cfg_mask_prob"):
        base.cfg_mask_prob = 0.0


class DistillTrainer(Trainer):
    """
    Trajectory Distribution Matching (TDM) & Decoupled-DMD Trainer
    for few-step Flow Matching distillation.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        distill_cfg = getattr(cfg, "distill", DictConfig({}))

        self.num_steps = int(getattr(distill_cfg, "num_steps", 4))
        self.cfg_scale = float(getattr(distill_cfg, "cfg_scale", 4.5))
        self.dm_weight = float(getattr(distill_cfg, "dm_weight", 1.0))
        self.negative_prompt = str(getattr(distill_cfg, "negative_prompt", ""))
        self.use_huber = bool(getattr(distill_cfg, "use_huber", True))
        self.huber_c = getattr(distill_cfg, "huber_c", None)
        self.use_dmd_norm = bool(
            getattr(distill_cfg, "use_dmd_norm", not self.use_huber)
        )
        self.decoupled_schedule = bool(
            getattr(distill_cfg, "decoupled_schedule", False)
        )
        self.use_separate = bool(getattr(distill_cfg, "use_separate", True))
        self.use_randmid = bool(getattr(distill_cfg, "use_randmid", False))
        self.fake_updates_per_step = int(
            getattr(distill_cfg, "fake_updates_per_step", 1)
        )
        self.tau_min = float(getattr(distill_cfg, "tau_min", 0.02))
        self.tau_max = float(getattr(distill_cfg, "tau_max", 0.98))
        self.shift = float(
            getattr(distill_cfg, "shift", getattr(cfg.train, "shift", 1.0))
        )
        self.max_seq_len = int(getattr(cfg.data, "max_seq_len", 227))
        self.sample_interval = int(getattr(cfg.sampling, "interval", 500))
        self.prompt_file = getattr(distill_cfg, "prompt_file", None)
        self.resolution = int(getattr(cfg.data, "resolution", 512))

        # Distillation freezes text encoder and disables SPRINT token dropping
        self.train_te = False
        for p in self.text_encoder.parameters():
            p.requires_grad_(False)
        self.text_encoder.eval()
        _disable_sprint_dropping(self.unet)

        raw_unet = _unwrap_module(self.unet)

        # 1. Frozen Real Teacher Model
        self.teacher_model = copy.deepcopy(raw_unet).to(self.device)
        self.teacher_model.eval()
        self.teacher_model.requires_grad_(False)

        # 2. Trainable Fake Score Model
        self.fake_model = copy.deepcopy(raw_unet).to(self.device)
        _disable_sprint_dropping(self.fake_model)
        self.fake_model.train()
        self.fake_model.requires_grad_(True)

        fake_state = None
        fake_ckpt = getattr(distill_cfg, "fake_checkpoint", None)
        if fake_ckpt and os.path.exists(fake_ckpt):
            fake_state = torch.load(fake_ckpt, map_location=self.device)
            self.fake_model.load_state_dict(fake_state["fake_model"], strict=True)
            if self.global_rank == 0:
                logging.info(f"Loaded fake score state from {fake_ckpt}")

        betas = tuple(getattr(distill_cfg, "betas", (0.0, 0.999)))
        gen_lr = float(getattr(distill_cfg, "gen_lr", cfg.train.lr))
        fake_lr = float(getattr(distill_cfg, "fake_lr", gen_lr * 5.0))
        weight_decay = float(getattr(cfg.train, "wd", 1e-2))

        self.optimizer = create_distill_optim(
            self.unet, cfg, lr=gen_lr, weight_decay=weight_decay, betas=betas
        )
        self.fake_optimizer = create_distill_optim(
            self.fake_model,
            cfg,
            lr=fake_lr,
            weight_decay=weight_decay,
            betas=betas,
        )

        total_steps = getattr(distill_cfg, "max_steps", None)
        self.lr_scheduler = create_scheduler(
            self.optimizer,
            self.dataloader,
            cfg,
            total_steps_override=total_steps,
            base_lr_override=gen_lr,
        )
        self.fake_lr_scheduler = create_scheduler(
            self.fake_optimizer,
            self.dataloader,
            cfg,
            total_steps_override=total_steps,
            base_lr_override=fake_lr,
        )

        if fake_state is not None and "fake_optim" in fake_state:
            self.fake_optimizer.load_state_dict(fake_state["fake_optim"])

        if self.is_ddp:
            self.fake_model = DDP(
                self.fake_model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                gradient_as_bucket_view=True,
            )
            comm_hook = None
            if self.autocast_dtype == torch.bfloat16:
                comm_hook = default.bf16_compress_hook
            elif self.autocast_dtype == torch.float16:
                comm_hook = default.fp16_compress_hook
            if comm_hook is not None:
                self.fake_model.register_comm_hook(state=None, hook=comm_hook)

        if self.compile_model and hasattr(torch, "compile"):
            self.teacher_model = torch.compile(self.teacher_model)
            self.fake_model = torch.compile(self.fake_model)

        # Flow Matching trajectory grid t=0 (noise) -> t=1 (clean)
        t_grid = torch.linspace(0.0, 1.0, self.num_steps + 1, device=self.device)
        if self.shift != 1.0:
            t_grid = t_grid / (self.shift - (self.shift - 1.0) * t_grid)
        self.t_grid = t_grid

        self.objective = TDMObjective(
            schedule=self.schedule,
            prediction_target=self.prediction_target,
            noise_scale=self.noise_scale,
            use_unet_mult=False if self.is_dit else True,
            cfg_scale=self.cfg_scale,
            dm_weight=self.dm_weight,
            use_huber=self.use_huber,
            huber_c=self.huber_c,
            use_dmd_norm=self.use_dmd_norm,
            decoupled_schedule=self.decoupled_schedule,
            use_separate=self.use_separate,
            use_randmid=self.use_randmid,
            tau_min=self.tau_min,
            tau_max=self.tau_max,
            compile_losses=self.compile_model,
        )

        self._uncond_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._prompt_stream = self._prompt_generator()

        if self.global_rank == 0:
            logging.info("=" * 60)
            logging.info("TDM / Decoupled-DMD Distillation Configuration:")
            logging.info(f"  Distilled Steps (K)       : {self.num_steps}")
            logging.info(f"  Teacher CFG Scale         : {self.cfg_scale}")
            logging.info(f"  DM Weight (Shield)        : {self.dm_weight}")
            logging.info(f"  Decoupled Schedule        : {self.decoupled_schedule}")
            logging.info(f"  Separate Intervals (TDM)  : {self.use_separate}")
            logging.info(f"  Pseudo-Huber Loss         : {self.use_huber}")
            logging.info(f"  Fake Updates per Step     : {self.fake_updates_per_step}")
            logging.info(f"  Gen LR / Fake LR          : {gen_lr:.2e} / {fake_lr:.2e}")
            logging.info("=" * 60)

    def _prompt_generator(self):
        if self.prompt_file:
            print(f"Prompt file: {self.prompt_file}")
            with open(self.prompt_file, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            records = (
                json.loads(raw)
                if raw.startswith("[")
                else [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
            )
            prompts: List[str] = []
            for item in records:
                if isinstance(item, str):
                    text = item
                elif isinstance(item, (list, tuple)):
                    text = item[1] if len(item) >= 2 else item[0]
                elif isinstance(item, dict):
                    text = item.get("prompt") or item.get("text", "")
                else:
                    raise ValueError(f"Unsupported prompt entry: {type(item)}")
                text = str(text).strip()
                if text:
                    prompts.append(text)

            if self.world_size > 1 and len(prompts) >= self.world_size:
                prompts = prompts[self.global_rank :: self.world_size]

            while True:
                random.shuffle(prompts)
                for p in prompts:
                    yield p

        # Unwrap StreamingTokenTierBatchSampler to reach iter_raw() directly.
        is_i1 = self.cfg.data.get("i1_dataset", False)
        target_tiers = self.cfg.data.get("target_aesthetic_tiers", None)
        if target_tiers is not None:
            target_tiers = {int(t) for t in target_tiers}

        ds = getattr(self.dataloader, "dataset", None)
        while ds is not None and not hasattr(ds, "iter_raw"):
            if hasattr(ds, "streaming_dataset"):
                ds = ds.streaming_dataset
            elif hasattr(ds, "dataset"):
                ds = ds.dataset
            else:
                break

        if ds is None or not hasattr(ds, "iter_raw"):
            raise RuntimeError(
                "Dataset does not expose iter_raw(); set distill.prompt_file."
            )

        while True:
            for raw_sample in ds.iter_raw():
                if target_tiers is not None:
                    tier = raw_sample.get("aesthetic_tier")
                    if tier is not None and int(tier) not in target_tiers:
                        continue

                raw_prompt = raw_sample.get("prompt") or raw_sample.get("text", "")
                if isinstance(raw_prompt, (list, tuple)):
                    valid = [str(p).strip() for p in raw_prompt if str(p).strip()]
                    if not valid:
                        continue
                    gen_prompt = valid[0] if is_i1 else ", ".join(valid)
                else:
                    gen_prompt = str(raw_prompt).strip()

                if gen_prompt:
                    yield gen_prompt

    def _build_distill_optim(
        self,
        model: torch.nn.Module,
        lr: float,
        wd: float,
        betas: Tuple[float, float],
    ) -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        if self.cfg.train.use_bitsandbytes:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, betas=betas, weight_decay=wd)
        return torch.optim.AdamW(
            params, lr=lr, betas=betas, weight_decay=wd, fused=True
        )

    @torch.no_grad()
    def _get_uncond_embeddings(
        self, seq_len: int, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len not in self._uncond_cache:
            tok, mask = self.tokenizer.encode(
                self.negative_prompt,
                max_len=seq_len,
                cfg_dropout_prob=0.0,
                tag_dropout_prob=0.0,
                shuffle_tags=False,
                is_natural_language=False,
            )
            tok = tok.unsqueeze(0).to(self.device)
            mask = mask.unsqueeze(0).to(self.device)
            with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                enc, attn_mask = self.text_encoder(tok, mask=mask)
            self._uncond_cache[seq_len] = (enc, attn_mask)

        enc, attn_mask = self._uncond_cache[seq_len]
        return enc.expand(batch_size, -1, -1), attn_mask.expand(batch_size, -1)

    @torch.no_grad()
    def _prepare_batch_inputs(
        self,
    ) -> Tuple[
        Tuple[int, int, int, int],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Matches RLTrainer.rollout_sampling prompt/pos_map preparation."""
        batch_size = self.cfg.train.batch_size
        prompts = [next(self._prompt_stream) for _ in range(batch_size)]
        is_nl = getattr(self.cfg.data, "i1_dataset", False)

        tokens_list, mask_list = [], []
        for prompt in prompts:
            tok, mask = self.tokenizer.encode(
                prompt,
                max_len=self.max_seq_len,
                cfg_dropout_prob=0.0,
                tag_dropout_prob=0.0,
                shuffle_tags=False,
                is_natural_language=is_nl,
            )
            tokens_list.append(tok)
            mask_list.append(mask)

        tokens = torch.stack(tokens_list).to(self.device)
        mask = torch.stack(mask_list).to(self.device)

        with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
            enc_states, attn_mask = self.text_encoder(tokens, mask=mask)

        vae_scale = 1 if self.pixel_training else 8
        h_lat = self.resolution // vae_scale
        w_lat = self.resolution // vae_scale
        pos_map = (
            compute_inference_pos_map(
                height=self.resolution,
                width=self.resolution,
                patch_size=self.patch_size,
                vae_scale=vae_scale,
                coord_system=self.coord_system,
                device=self.device,
                dtype=self.dtype,
            )
            .unsqueeze(0)
            .repeat(batch_size, 1, 1)
        )

        noise_shape = (batch_size, self.in_channels, h_lat, w_lat)
        return noise_shape, enc_states, attn_mask, pos_map

    @torch.no_grad()
    def _rollout_trajectory(
        self,
        noise: torch.Tensor,
        enc_states: torch.Tensor,
        attn_mask: torch.Tensor,
        pos_map: Optional[torch.Tensor],
    ) -> List[torch.Tensor]:
        """Generates deterministic K-step student ODE trajectory."""
        student = self.unet
        was_training = student.training
        student.eval()

        traj: List[torch.Tensor] = []
        latents = noise
        use_unet_mult = not self.is_dit
        bsz = latents.shape[0]

        for i in range(self.num_steps):
            traj.append(latents)
            t_curr = self.t_grid[i]
            t_next = self.t_grid[i + 1]
            dt = t_next - t_curr

            t_batch = torch.full((bsz,), t_curr, device=self.device)
            t_input = t_batch * 1000.0 if use_unet_mult else t_batch
            kwargs: Dict[str, Any] = {
                "encoder_hidden_states": enc_states,
                "attention_mask": attn_mask,
            }
            if pos_map is not None:
                kwargs["pos_map"] = pos_map

            with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                model_output = student(latents, t_input, **kwargs)

            t_view = t_batch.view(-1, *([1] * (latents.ndim - 1)))
            alpha, sigma, d_alpha, d_sigma = self.schedule.get_coefficients(t_view)
            if self.noise_scale != 1.0:
                sigma = sigma * self.noise_scale
                d_sigma = d_sigma * self.noise_scale
            _, _, velocity = self.objective._solve_linear_system(
                model_output, latents, alpha, sigma, d_alpha, d_sigma
            )
            latents = (latents.float() + velocity.float() * dt).to(latents.dtype)

        if was_training:
            student.train()
        return traj

    def _sample_trajectory_inputs(
        self, traj: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = traj[0].shape[0]
        step_idx = torch.randint(0, self.num_steps, (bsz,), device=self.device)
        traj_stack = torch.stack(traj, dim=0)
        batch_idx = torch.arange(bsz, device=self.device)
        z_in = traj_stack[step_idx, batch_idx]
        t_start = self.t_grid[step_idx]
        t_end = self.t_grid[step_idx + 1]
        return z_in, t_start, t_end

    def train_step(
        self,
        is_update_step: bool = True,
    ) -> Dict[str, torch.Tensor]:
        noise_shape, enc_states, attn_mask, pos_map = self._prepare_batch_inputs()
        bsz = noise_shape[0]
        noise = (
            torch.randn(noise_shape, device=self.device, dtype=self.dtype)
            * self.noise_scale
        )
        traj = self._rollout_trajectory(noise, enc_states, attn_mask, pos_map)

        fake_metrics: Dict[str, torch.Tensor] = {}
        # 1. Update Fake Score Network
        self.fake_model.train()
        for f_idx in range(self.fake_updates_per_step):
            z_in, t_start, t_end = self._sample_trajectory_inputs(traj)
            is_last_fake = f_idx == (self.fake_updates_per_step - 1)
            sync_fake = is_update_step or not is_last_fake
            fake_ctx = (
                self.fake_model.no_sync()
                if (self.is_ddp and not sync_fake)
                else contextlib.nullcontext()
            )
            with fake_ctx:
                with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                    f_loss, fake_metrics = self.objective.fake_loss(
                        fake_model=self.fake_model,
                        student_model=self.unet,
                        z_in=z_in,
                        t_start=t_start,
                        t_end=t_end,
                        condition=enc_states,
                        attention_mask=attn_mask,
                        pos_map=pos_map,
                    )
                    scaled_f = (
                        f_loss / self.cfg.train.gradient_accumulation_steps
                        if is_last_fake
                        else f_loss
                    )
                if self.scaler:
                    self.scaler.scale(scaled_f).backward()
                else:
                    scaled_f.backward()

            # Step immediately for intermediate TTUR updates
            if not is_last_fake:
                self._step_optimizer(
                    self.fake_model,
                    self.fake_optimizer,
                    self.fake_lr_scheduler,
                )

        # 2. Update Student Generator
        self.unet.train()
        z_in, t_start, t_end = self._sample_trajectory_inputs(traj)
        uncond_enc, uncond_mask = self._get_uncond_embeddings(enc_states.shape[1], bsz)

        gen_ctx = (
            self.unet.no_sync()
            if (self.is_ddp and not is_update_step)
            else contextlib.nullcontext()
        )
        with gen_ctx:
            with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                g_loss, gen_metrics = self.objective.generator_loss(
                    student_model=self.unet,
                    teacher_model=self.teacher_model,
                    fake_model=self.fake_model,
                    z_in=z_in,
                    t_start=t_start,
                    t_end=t_end,
                    condition=enc_states,
                    uncond_condition=uncond_enc,
                    attention_mask=attn_mask,
                    uncond_attention_mask=uncond_mask,
                    pos_map=pos_map,
                )
                scaled_g = g_loss / self.cfg.train.gradient_accumulation_steps
            if self.scaler:
                self.scaler.scale(scaled_g).backward()
            else:
                scaled_g.backward()

        return {**fake_metrics, **gen_metrics}

    def _step_optimizer(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
    ) -> float:
        if self.scaler:
            self.scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_norm)
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_norm)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()
        return norm.item() if isinstance(norm, torch.Tensor) else float(norm)

    @torch.no_grad()
    def sample_and_evaluate(
        self,
        epoch: int,
        step: int,
        io_executor: Optional[ThreadPoolExecutor] = None,
    ) -> None:
        if self.global_rank != 0 or not self.sample_configs:
            return

        logging.info(
            f"Generating {self.num_steps}-step distilled samples at step {step}"
        )
        unet_infer = self.unet.module if self.is_ddp else self.unet
        unet_infer.eval()

        # Override CFG=1.0 and steps=num_steps since CFG is distilled
        distill_cfgs = [
            {
                **c,
                "sample_steps": self.num_steps,
                "cfg_scale": 1.0,
                "shift": self.shift,
            }
            for c in self.sample_configs
        ]

        ema_ctx = (
            self.ema.average_parameters(unet_infer)
            if (self.ema is not None and getattr(self.ema, "use_ema", False))
            else contextlib.nullcontext()
        )
        with ema_ctx:
            images = generate_samples(
                unet=unet_infer,
                text_encoder=self.text_encoder,
                tokenizer=self.tokenizer,
                vae=self.vae,
                schedule=self.schedule,
                sample_configs=distill_cfgs,
                diffusion_type=self.cfg.train.objective,
                device=self.device,
                dtype=self.dtype,
                use_unet_mult=False if self.is_dit else True,
                vae_mean=self.vae_mean,
                vae_std=self.vae_std,
                vae_batch_size=1,
                in_channels=self.in_channels,
                coord_system=self.coord_system,
                pixel_sampling=self.pixel_training,
                prediction_target=self.prediction_target,
                noise_scale=self.noise_scale,
                clip_prediction=getattr(
                    self.cfg.sampling, "clip_prediction", self.pixel_training
                ),
                dynamic_thresholding=getattr(
                    self.cfg.sampling,
                    "dynamic_thresholding",
                    self.pixel_training,
                ),
            )

        prompts = [c.get("prompt", "") for c in distill_cfgs]
        if io_executor is not None:
            io_executor.submit(
                log_image,
                images,
                prompts,
                epoch + 1,
                step,
                False,
                self.sample_dir,
            )
        else:
            log_image(images, prompts, epoch + 1, step, False, self.sample_dir)

        unet_infer.train()

    def _save_all(self, epoch: int) -> None:
        if self.global_rank != 0:
            return
        u_save = _unwrap_module(self.unet)
        save_checkpoint(
            epoch=epoch + 1,
            global_step=self.global_step,
            unet=u_save,
            text_encoder=self.text_encoder,
            optimizer=self.optimizer,
            scheduler=self.lr_scheduler,
            train_te=False,
            hf_repo=self.cfg.logging.hf_repo,
            ema=self.ema,
            config=self.cfg,
        )
        # Save fake score model + optimizer for training resumption
        fake_path = os.path.join(self.output_dir, f"fake_step_{self.global_step}.pt")
        torch.save(
            {
                "fake_model": _unwrap_module(self.fake_model).state_dict(),
                "fake_optim": self.fake_optimizer.state_dict(),
            },
            fake_path,
        )

    def _log_step(
        self,
        epoch: int,
        metrics: Dict[str, torch.Tensor],
        gen_norm: float,
        fake_norm: float,
        pbar: tqdm,
    ) -> None:
        gen_loss_val = metrics["loss"].item()
        fake_loss_val = metrics["fake_loss"].item()
        is_weight_val = metrics["is_weight"].item()
        dm_norm_val = metrics["dm_norm"].item()
        ca_norm_val = metrics["ca_norm"].item()
        gen_lr = self.optimizer.param_groups[0]["lr"]
        fake_lr = self.fake_optimizer.param_groups[0]["lr"]

        pbar.set_postfix(
            {
                "step": f"{self.global_step}",
                "g_loss": f"{gen_loss_val:.4f}",
                "f_loss": f"{fake_loss_val:.4f}",
                "dm": f"{dm_norm_val:.3f}",
                "ca": f"{ca_norm_val:.3f}",
            }
        )

        if is_wandb_initialized():
            log_metrics(
                {
                    "distill/gen_loss": gen_loss_val,
                    "distill/fake_loss": fake_loss_val,
                    "distill/is_weight": is_weight_val,
                    "distill/dm_norm": dm_norm_val,
                    "distill/ca_norm": ca_norm_val,
                    "distill/gen_grad_norm": gen_norm,
                    "distill/fake_grad_norm": fake_norm,
                    "distill/gen_lr": gen_lr,
                    "distill/fake_lr": fake_lr,
                    "epoch": epoch + 1,
                },
                step=self.global_step,
                commit=False,
            )

    def fit(self, timestamp: Optional[str] = None) -> None:
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

        run_name = f"{self.cfg.logging.wandb_run_name_prefix}-{timestamp}"
        base_save_dir = self.cfg.logging.get("save_dir", "results")
        self.output_dir = os.path.join(base_save_dir, "distill", timestamp)
        self.sample_dir = os.path.join(self.output_dir, "samples")

        if self.global_rank == 0:
            os.makedirs(self.sample_dir, exist_ok=True)
            cfg_dict = {
                **OmegaConf.to_container(self.cfg.logging),
                **OmegaConf.to_container(self.cfg.data),
                **OmegaConf.to_container(self.cfg.train),
                **OmegaConf.to_container(self.cfg.models),
                **OmegaConf.to_container(self.cfg.sampling),
            }
            if hasattr(self.cfg, "distill"):
                cfg_dict.update(OmegaConf.to_container(self.cfg.distill))
            init_wandb(
                self.cfg.logging.project,
                run_name=run_name,
                entity=self.cfg.logging.wandb_entity,
                config=cfg_dict,
            )
            init_hfapi()

        distill_cfg = getattr(self.cfg, "distill", DictConfig({}))
        total_epochs = int(getattr(self.cfg.train, "epochs", 100))
        grad_accum = max(1, int(self.cfg.train.gradient_accumulation_steps))
        max_steps = getattr(distill_cfg, "max_steps", None)
        steps_per_epoch = int(getattr(distill_cfg, "steps_per_epoch", 1000))
        save_interval = int(getattr(self.cfg.logging, "save_interval", 500))
        global_batch = self.cfg.train.batch_size * grad_accum * self.world_size

        self.optimizer.zero_grad(set_to_none=True)
        self.fake_optimizer.zero_grad(set_to_none=True)
        last_epoch = self.start_epoch
        steps_since_sample = 0

        t_start = torch.cuda.Event(enable_timing=True)
        t_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t_start.record()

        with ThreadPoolExecutor(max_workers=1) as io_executor:
            for epoch in range(self.start_epoch, total_epochs):
                last_epoch = epoch
                pbar = tqdm(
                    range(steps_per_epoch * grad_accum),
                    desc=f"Distill Epoch {epoch + 1}/{total_epochs}",
                    disable=self.global_rank != 0,
                    leave=False,
                )

                for step in pbar:
                    is_update = (step + 1) % grad_accum == 0
                    metrics = self.train_step(is_update_step=is_update)

                    if not is_update:
                        continue

                    fake_norm = self._step_optimizer(
                        self.fake_model,
                        self.fake_optimizer,
                        self.fake_lr_scheduler,
                    )
                    gen_norm = self._step_optimizer(
                        self.unet, self.optimizer, self.lr_scheduler
                    )

                    if self.ema is not None:
                        base_unet = self.unet.module if self.is_ddp else self.unet
                        self.ema.update(base_unet)

                    self.global_step += 1
                    steps_since_sample += 1

                    if self.global_rank == 0:
                        self._log_step(epoch, metrics, gen_norm, fake_norm, pbar)

                        if (
                            self.sample_configs
                            and self.global_step % self.sample_interval == 0
                        ):
                            t_end.record()
                            torch.cuda.synchronize()
                            elapsed = max(t_start.elapsed_time(t_end) / 1000.0, 1e-6)
                            imgs_per_sec = steps_since_sample * global_batch / elapsed
                            logging.info(
                                f"[Ep {epoch + 1} | "
                                f"Step {self.global_step}] "
                                f"imgs/s={imgs_per_sec:.1f}"
                            )
                            if is_wandb_initialized():
                                log_metrics(
                                    {"distill/imgs_per_sec": imgs_per_sec},
                                    step=self.global_step,
                                    commit=False,
                                )
                            steps_since_sample = 0

                            self.sample_and_evaluate(
                                epoch,
                                self.global_step,
                                io_executor=io_executor,
                            )
                            t_start.record()

                    if self.global_step % save_interval == 0:
                        self._save_all(epoch)

                    if max_steps and self.global_step >= int(max_steps):
                        break

                gc.collect()
                torch.cuda.empty_cache()

                if max_steps and self.global_step >= int(max_steps):
                    break

            self._save_all(last_epoch)

        if self.world_size > 1:
            dist.destroy_process_group()
        if self.global_rank == 0 and is_wandb_initialized():
            wandb.finish()
