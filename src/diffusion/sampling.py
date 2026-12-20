import math
import torch
from collections import defaultdict
from typing import List, Dict, Any, Optional
from PIL import Image
from src.diffusion.schedules import BaseSchedule
from src.diffusion.objectives import time_snr_shift


def encode_tokens_batch(
    input_ids: torch.Tensor,
    text_encoder: torch.nn.Module,
    tokenizer: Any,
    max_length: int,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Encodes a batch of token IDs using the text encoder, handling long prompts
    by chunking if necessary.
    """
    tokenizer_max_length = tokenizer.model_max_length

    # chunking
    if input_ids.shape[-1] > tokenizer_max_length:
        processed_ids = []
        for iids_single in input_ids:
            chunks = []
            # Chunk with overlap/special tokens
            for i in range(
                1, max_length - tokenizer_max_length + 2, tokenizer_max_length - 2
            ):
                ids_chunk = torch.cat(
                    [
                        iids_single[0].unsqueeze(0),  # BOS
                        iids_single[i : i + tokenizer_max_length - 2],
                        iids_single[-1].unsqueeze(0),  # EOS
                    ]
                )
                # padding/EOS for chunks
                if (
                    ids_chunk[-2] != tokenizer.eos_token_id
                    and ids_chunk[-2] != tokenizer.pad_token_id
                ):
                    ids_chunk[-1] = tokenizer.eos_token_id
                if ids_chunk[1] == tokenizer.pad_token_id:
                    ids_chunk[1] = tokenizer.eos_token_id
                chunks.append(ids_chunk)
            processed_ids.append(torch.stack(chunks))

        # [B, num_chunks, 77]
        processed_ids = torch.stack(processed_ids)
        batch_size, num_chunks, _ = processed_ids.shape
        input_ids_for_encoder = processed_ids.reshape(-1, tokenizer_max_length)
    else:
        input_ids_for_encoder = input_ids
        batch_size = input_ids.size(0)

    encoder_output = text_encoder(input_ids_for_encoder.to(device))
    # [B*chunks, 77, Dim]
    text_embeddings = encoder_output[-1][-2]
    text_embeddings = text_encoder.text_model.final_layer_norm(text_embeddings)

    # Reshape and concatenate
    if input_ids.shape[-1] > tokenizer_max_length:
        text_embeddings = text_embeddings.reshape(
            batch_size, -1, text_embeddings.shape[-1]
        )
        states_list = [text_embeddings[:, 0].unsqueeze(1)]  # BOS
        for i in range(1, max_length, tokenizer_max_length):
            states_list.append(text_embeddings[:, i : i + tokenizer_max_length - 2])
        states_list.append(text_embeddings[:, -1].unsqueeze(1))  # EOS
        text_embeddings = torch.cat(states_list, dim=1)
        text_embeddings = text_embeddings[:, :max_length, :]

    return text_embeddings


def compute_inference_pos_map(
    height: int,
    width: int,
    patch_size: int = 2,
    vae_scale: int = 8,
    zoom: float = 1.0,
    x_shift: float = 0.0,
    y_shift: float = 0.0,
    coord_system: str = "aspect_norm",
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Computes patch-unit 2D RoPE position map for arbitrary aspect ratio

    and viewport camera controls.
    """
    num_h = (height // vae_scale) // patch_size
    num_w = (width // vae_scale) // patch_size

    if coord_system == "aspect_norm":
        r_h = math.sqrt(height / width)
        r_w = math.sqrt(width / height)

        y_centers = (
            torch.arange(num_h, dtype=torch.float32, device=device) + 0.5
        ) / float(num_h)
        x_centers = (
            torch.arange(num_w, dtype=torch.float32, device=device) + 0.5
        ) / float(num_w)

        grid_y = y_centers * (2.0 * r_h) - r_h
        grid_x = x_centers * (2.0 * r_w) - r_w
        mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing="ij")

        # Camera viewport manipulations in aspect-normalized space
        mesh_y = (mesh_y / zoom) + (y_shift * 2.0 * r_h)
        mesh_x = (mesh_x / zoom) + (x_shift * 2.0 * r_w)
    else:
        y_pos = torch.arange(num_h, dtype=torch.float32, device=device)
        x_pos = torch.arange(num_w, dtype=torch.float32, device=device)
        mesh_y, mesh_x = torch.meshgrid(y_pos, x_pos, indexing="ij")

        # Center-anchored zoom and normalized shift scaled to patch count
        center_y = (num_h - 1.0) / 2.0
        center_x = (num_w - 1.0) / 2.0
        # this produces pos ids at distance diff from 1 patch
        mesh_y = (mesh_y - center_y) / zoom + center_y + y_shift * num_h
        mesh_x = (mesh_x - center_x) / zoom + center_x + x_shift * num_w

    pos_map = torch.stack((mesh_y, mesh_x), dim=-1).flatten(0, 1)
    return pos_map.to(dtype=dtype)


def apply_dynamic_threshold(
    pred_x: torch.Tensor,
    percentile: float = 0.995,
    max_val: float = 1.0,
    t_val: float = 1.0,
) -> torch.Tensor:
    """
    Applies Imagen-style dynamic thresholding across spatial dimensions
    to preserve chromaticity ratios and prevent color gamut burn.
    """
    # Only apply once coarse structure has formed (t >= 0.3)
    if t_val < 0.3 or not (0.0 < percentile <= 1.0):
        return pred_x.clamp(-max_val, max_val)

    orig_dtype = pred_x.dtype
    bsz = pred_x.shape[0]
    flat = pred_x.detach().abs().reshape(bsz, -1)

    num_elements = flat.shape[1]
    k = min(num_elements, max(1, int(num_elements * percentile)))

    s = torch.kthvalue(flat, k, dim=1).values
    s = torch.clamp(s, min=max_val)

    view_shape = (bsz,) + (1,) * (pred_x.ndim - 1)
    s = s.view(view_shape).to(orig_dtype)

    return (pred_x / s).clamp(-max_val, max_val)


def convert_pred_to_velocity(
    model_out: torch.Tensor,
    z: torch.Tensor,
    t: torch.Tensor,
    schedule: BaseSchedule,
    prediction_target: str = "v",
    noise_scale: float = 1.0,
    clip_prediction: bool = False,
    dynamic_thresholding: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Converts raw model output (v, x, or eps) into flow velocity v.
    Returns (v_pred, x_pred), where x_pred is None for v-prediction.
    """
    if prediction_target == "v":
        return model_out, None

    view_shape = (-1,) + (1,) * (z.ndim - 1)
    alpha, sigma, d_alpha, d_sigma = [
        c.view(view_shape) for c in schedule.get_coefficients(t)
    ]
    if noise_scale != 1.0:
        sigma = sigma * noise_scale
        d_sigma = d_sigma * noise_scale

    if prediction_target == "x":
        pred_x = model_out
        if dynamic_thresholding:
            pred_x = apply_dynamic_threshold(pred_x, t_val=float(t[0].item()))
        elif clip_prediction:
            pred_x = pred_x.clamp(-1.0, 1.0)
        min_sigma = (
            0.05 * noise_scale if (clip_prediction or dynamic_thresholding) else 1e-2
        )
        sigma_safe = sigma.clamp(min=min_sigma)
        eps_recon = (z - alpha * pred_x) / sigma_safe
        v_pred = d_alpha * pred_x + d_sigma * eps_recon
        return v_pred, pred_x

    if prediction_target == "eps":
        alpha_safe = alpha.clamp(min=1e-5)
        pred_x = (z - sigma * model_out) / alpha_safe
        if clip_prediction:
            pred_x = pred_x.clamp(-1.0, 1.0)
        v_pred = d_alpha * pred_x + d_sigma * model_out
        return v_pred, pred_x

    raise ValueError(f"Unknown prediction target: {prediction_target}")


class CFGModelWrapper:
    """
    Wraps the model for CFG. When cfg_scale <= 1.0 or unconditional
    embeddings are uninitialized, it executes a single conditional pass.
    """

    def __init__(
        self,
        unet: torch.nn.Module,
        combined_embeddings: torch.Tensor,
        cfg_scale: float,
        device: torch.device,
        autocast_dtype: torch.dtype,
        is_ddpm: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        use_unet_mult: bool = True,
        pos_map: Optional[torch.Tensor] = None,
        is_conditional: bool = True,
        cfg_interval: tuple[float, float] = (0.0, 1.0),
    ):
        self.unet = unet
        self.combined_embeddings = combined_embeddings
        self.cfg_scale = cfg_scale
        self.device = device
        self.autocast_dtype = autocast_dtype
        self.is_ddpm = is_ddpm
        self.attention_mask = attention_mask
        self.use_unet_mult = use_unet_mult
        self.pos_map = pos_map
        self.is_conditional = is_conditional
        self.cfg_interval = tuple(cfg_interval)

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]

        t_val = t[0].item() / 1000.0 if self.use_unet_mult else t[0].item()
        in_interval = self.cfg_interval[0] <= t_val <= self.cfg_interval[1]
        active_cfg = self.cfg_scale if in_interval else 1.0
        if self.is_conditional and active_cfg > 1.0:
            x_in = torch.cat([x] * 2, dim=0)
            t_in = torch.cat([t] * 2, dim=0)
            t_model = t_in * 1000.0 if self.use_unet_mult else t_in

            model_kwargs = {}
            if self.pos_map is not None:
                model_kwargs["pos_map"] = torch.cat([self.pos_map] * 2, dim=0)

            with torch.autocast(
                device_type="cuda", dtype=self.autocast_dtype, enabled=True
            ):
                out = self.unet(
                    x_in,
                    t_model,
                    encoder_hidden_states=self.combined_embeddings,
                    attention_mask=self.attention_mask,
                    **model_kwargs,
                )
            out_uncond, out_cond = out.chunk(2, dim=0)
            return out_uncond + active_cfg * (out_cond - out_uncond)
        else:
            t_model = t * 1000.0 if self.use_unet_mult else t
            model_kwargs = {}
            if self.pos_map is not None:
                model_kwargs["pos_map"] = self.pos_map

            # If combined embeddings contain both [uncond, cond], pick cond
            emb = self.combined_embeddings
            mask = self.attention_mask
            if emb is not None and emb.shape[0] == batch_size * 2:
                emb = emb[batch_size:]
                if mask is not None:
                    mask = mask[batch_size:]

            with torch.autocast(
                device_type="cuda", dtype=self.autocast_dtype, enabled=True
            ):
                return self.unet(
                    x,
                    t_model,
                    encoder_hidden_states=emb,
                    attention_mask=mask,
                    **model_kwargs,
                )


def linear_shift_schedule(steps, shift=1.0):
    sigmas = torch.linspace(0, 1, steps + 1)
    if shift > 1.0:
        sigmas = time_snr_shift(sigmas, shift)

    sigmas = torch.flip(sigmas, dims=[0])
    return sigmas


@torch.no_grad()
def sample_euler(
    model_wrapper: CFGModelWrapper,
    schedule: BaseSchedule,
    x: torch.Tensor,
    prediction_target: str = "v",
    num_steps: int = 25,
    shift: float = 1.0,
    clip_prediction: bool = False,
    noise_scale: float = 1.0,
    dynamic_thresholding: bool = False,
) -> torch.Tensor:
    """
    Forward Euler ODE Solver integrating t=0 (Noise) -> t=1 (Data)
    with prediction target inversion, noise scale, and thresholding.
    """
    device = x.device
    z = x.clone()

    t_grid = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    if shift != 1.0:
        t_grid = t_grid / (shift - (shift - 1.0) * t_grid)

    dt_steps = t_grid[1:] - t_grid[:-1]

    for i in range(num_steps):
        t_curr = t_grid[i]
        dt = dt_steps[i]

        t_input = torch.full((z.shape[0],), t_curr, device=device)
        pred = model_wrapper(z, t_input)

        view_shape = (-1,) + (1,) * (z.ndim - 1)
        alpha, sigma, d_alpha, d_sigma = [
            coeff.view(view_shape) for coeff in schedule.get_coefficients(t_input)
        ]

        if noise_scale != 1.0:
            sigma = sigma * noise_scale
            d_sigma = d_sigma * noise_scale

        if prediction_target == "v":
            v = pred
        elif prediction_target == "x":
            # Dynamic thresholding or clamping on x0 prediction
            if dynamic_thresholding:
                pred = apply_dynamic_threshold(pred, t_val=t_curr.item())
            elif clip_prediction:
                pred = pred.clamp(-1.0, 1.0)

            # Direct step to clean target at final boundary
            if (i == num_steps - 1) or (t_curr + dt >= 0.999):
                z = pred
                break

            # here we could use jit 0.05
            min_sigma = (
                0.05 * noise_scale
                if (clip_prediction or dynamic_thresholding)
                else 1e-2
            )

            sigma_safe = sigma.clamp(min=min_sigma)
            eps_recon = (z - alpha * pred) / sigma_safe
            v = d_alpha * pred + d_sigma * eps_recon
        elif prediction_target == "eps":
            alpha_safe = alpha.clamp(min=1e-5)
            x_recon = (z - sigma * pred) / alpha_safe
            if clip_prediction:
                x_recon = x_recon.clamp(-1.0, 1.0)
            v = d_alpha * x_recon + d_sigma * pred
        else:
            raise ValueError(f"Unknown prediction target: {prediction_target}")

        z = z + v * dt

    if clip_prediction:
        z = z.clamp(-1.0, 1.0)

    return z


@torch.no_grad()
def sample_res_multistep(
    model_wrapper: CFGModelWrapper,
    x: torch.Tensor,
    sigmas: torch.Tensor,
):
    """
    A second-order multistep sampler (Adams-Bashforth / Heun variant).
    """
    # x is starting noise
    d_prev = None  # Previous derivative (velocity)

    for i in range(len(sigmas) - 1):
        sigma_cur = sigmas[i]
        sigma_next = sigmas[i + 1]

        t_batch = torch.full((x.shape[0],), sigma_cur, device=x.device)

        v_cur = model_wrapper(x, t_batch)
        d_cur = v_cur

        if d_prev is None or sigma_next == 0:
            # First step uses the Euler method.
            dt = sigma_next - sigma_cur
            x = x + d_cur * dt
        else:
            # Second-order Adams-Bashforth method.
            h = sigma_next - sigma_cur
            h_prev = sigmas[i] - sigmas[i - 1]
            x = x + (1.5 * d_cur - 0.5 * d_prev * (h / h_prev)) * h

        d_prev = d_cur
    return x


@torch.no_grad()
def sample_ddpm(
    model_wrapper: CFGModelWrapper,
    schedule: BaseSchedule,
    x: torch.Tensor,
    steps: int,
    eta: float = 0.0,
):
    """
    Sampling for DDPM/DDIM models (epsilon-prediction).
    Uses the unified view via schedule coefficients.
    """
    timesteps = torch.linspace(1, 0, steps + 1, device=x.device)

    # Skip the very last 0.0 in the loop
    seq = timesteps[:-1]

    for i, t_val in enumerate(seq):
        t_curr = t_val
        t_prev = timesteps[i + 1]

        # alpha (signal scale), sigma (noise scale)
        alpha_t, sigma_t, _, _ = schedule.get_coefficients(t_curr)

        # Boundary Condition for Final Step
        if i == steps - 1:
            alpha_prev = torch.ones_like(alpha_t)
            sigma_prev = torch.zeros_like(sigma_t)
        else:
            alpha_prev, sigma_prev, _, _ = schedule.get_coefficients(t_prev)

        # Broadcast
        alpha_t = alpha_t.view(-1, 1, 1, 1)
        sigma_t = sigma_t.view(-1, 1, 1, 1)
        alpha_prev = alpha_prev.view(-1, 1, 1, 1)
        sigma_prev = sigma_prev.view(-1, 1, 1, 1)

        t_batch = torch.full((x.shape[0],), t_curr, device=x.device)
        eps_pred = model_wrapper(x, t_batch)

        # 2. DDIM Step
        # Estimate x0 (Data)
        # x_t = alpha_t * x0 + sigma_t * eps
        # -> x0 = (x_t - sigma_t * eps) / alpha_t
        pred_x0 = (x - sigma_t * eps_pred) / alpha_t

        sigma_d = eta * 0.0
        if eta > 0:
            pass

        dir_xt = torch.sqrt(torch.clamp(sigma_prev**2 - sigma_d**2, min=0)) * eps_pred

        noise = torch.randn_like(x) if eta > 0 else 0.0

        x = alpha_prev * pred_x0 + dir_xt + sigma_d * noise

    return x


# TODO: implement dpm solver
def generate_samples(
    unet: torch.nn.Module,
    text_encoder: torch.nn.Module,
    tokenizer: Any,
    vae: torch.nn.Module,
    schedule: BaseSchedule,
    sample_configs: List[Dict[str, Any]],
    global_batch_size: int = 4,
    diffusion_type: str = "flow_matching",
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    autocast_dtype: torch.dtype = torch.bfloat16,
    use_unet_mult: bool = True,
    vae_mean: float = 0.0,
    vae_std: float = 0.18215,
    in_channels: int = 4,
    coord_system: str = "aspect_norm",
    pixel_sampling: bool = False,
    prediction_target: str = "v",
    noise_scale: float = 1.0,
    clip_prediction: bool = False,
    dynamic_thresholding: bool = False,
    cfg_interval: tuple[float, float] = (0.0, 1.0),
    vae_batch_size: int = 4,
) -> List[Image.Image]:
    """
    Main entry point for generating samples during training.
    """
    if not sample_configs:
        return []

    unet.eval()
    text_encoder.eval()
    if not pixel_sampling:
        vae.eval()
        vae.to(device)
    torch.cuda.empty_cache()

    all_images = {}

    total_samples = len(sample_configs)

    # 1. Group prompts by structural parameters that govern batch tensor shape
    # and synchronous ODE trajectory steps
    buckets = defaultdict(list)
    for idx, cfg in enumerate(sample_configs):
        bucket_key = (
            cfg.get("height", 512),
            cfg.get("width", 512),
            cfg.get("sample_steps", 25),
            cfg.get("cfg_scale", 7.0),
            cfg.get("shift", 1.0),
        )
        buckets[bucket_key].append((idx, cfg))

    # 2. Process each bucket in batches up to global_batch_size
    for (H, W, steps, cfg_scale, shift), bucket_items in buckets.items():
        num_items = len(bucket_items)
        for b_start in range(0, num_items, global_batch_size):
            batch_chunk = bucket_items[b_start : b_start + global_batch_size]
            batch_indices = [item[0] for item in batch_chunk]
            batch_configs = [item[1] for item in batch_chunk]
            curr_bs = len(batch_configs)

            batch_prompts = [c.get("prompt", "") for c in batch_configs]
            batch_neg = [c.get("negative_prompt", "") for c in batch_configs]

            with torch.no_grad():
                # 3. Independent per-sample noise generation based on seeds
                latents_list = []
                for c in batch_configs:
                    seed = c.get("seed", 42)
                    gen = torch.Generator(device=device).manual_seed(seed)
                    spatial_h = H if pixel_sampling else H // 8
                    spatial_w = W if pixel_sampling else W // 8
                    lat = torch.randn(
                        (1, in_channels, spatial_h, spatial_w),
                        device=device,
                        generator=gen,
                        dtype=dtype,
                    )
                    lat = lat * noise_scale
                    latents_list.append(lat)
                latents = torch.cat(latents_list, dim=0)

                # 4. Text tokenization and multi-tier length bucketing
                full_prompts = batch_neg + batch_prompts
                lengths = [tokenizer.get_length(p) for p in full_prompts]
                max_p_len = max(lengths) if lengths else 77
                target_len = 77
                for tier_len in [77, 152, 227, 256]:
                    if max_p_len <= tier_len:
                        target_len = tier_len
                        break
                else:
                    target_len = max(256, max_p_len)

                tokens_list, mask_list = [], []
                for p in full_prompts:
                    tok, m = tokenizer.encode(
                        p,
                        max_len=target_len,
                        cfg_dropout_prob=0.0,
                        tag_dropout_prob=0.0,
                        shuffle_tags=False,
                    )
                    tokens_list.append(tok)
                    mask_list.append(m)

                tokens = torch.stack(tokens_list).to(device)
                attention_mask = torch.stack(mask_list).to(device)
                embeddings, attention_mask = text_encoder(tokens, mask=attention_mask)

                # 5. Build per-sample RoPE Continuous 2D Position Map
                patch_size = getattr(unet, "patch_size", None)
                if patch_size is None and hasattr(unet, "_orig_mod"):
                    patch_size = getattr(unet._orig_mod, "patch_size", None)
                if patch_size is None and hasattr(unet, "module"):
                    target = unet.module
                    patch_size = getattr(target, "patch_size", None)
                    if patch_size is None and hasattr(target, "_orig_mod"):
                        patch_size = getattr(target._orig_mod, "patch_size", None)
                default_p = 16 if pixel_sampling else 2
                p_size = patch_size if patch_size is not None else default_p

                pos_maps = []
                for c in batch_configs:
                    if "pos_map" in c and c["pos_map"] is not None:
                        pm = c["pos_map"].to(device=device, dtype=dtype)
                        if pm.dim() == 2:
                            pm = pm.unsqueeze(0)
                        pos_maps.append(pm)
                    else:
                        zoom = c.get("zoom", 1.0)
                        x_shift = c.get("x_shift", 0.0)
                        y_shift = c.get("y_shift", 0.0)
                        has_camera = zoom != 1.0 or x_shift != 0.0 or y_shift != 0.0
                        if patch_size is not None or has_camera:
                            single_pos = compute_inference_pos_map(
                                height=H,
                                width=W,
                                patch_size=p_size,
                                vae_scale=1 if pixel_sampling else 8,
                                zoom=zoom,
                                x_shift=x_shift,
                                y_shift=y_shift,
                                coord_system=coord_system,
                                device=device,
                                dtype=dtype,
                            )
                            pos_maps.append(single_pos.unsqueeze(0))

                pos_map = torch.cat(pos_maps, dim=0) if len(pos_maps) > 0 else None

                model_wrapper = CFGModelWrapper(
                    unet=unet,
                    combined_embeddings=embeddings,
                    cfg_scale=cfg_scale,
                    device=device,
                    autocast_dtype=autocast_dtype,
                    is_ddpm=(diffusion_type == "ddpm"),
                    attention_mask=attention_mask,
                    use_unet_mult=use_unet_mult,
                    pos_map=pos_map,
                    cfg_interval=cfg_interval,
                )

                # 6. Trajectory integration (DDPM or Flow Matching Euler ODE)
                if diffusion_type == "ddpm":
                    if schedule is None:
                        raise ValueError("Schedule must be provided for DDPM sampling")
                    latents = sample_ddpm(model_wrapper, schedule, latents, steps)
                else:
                    latents = sample_euler(
                        model_wrapper=model_wrapper,
                        schedule=schedule,
                        x=latents,
                        prediction_target=prediction_target,
                        num_steps=steps,
                        shift=shift,
                        clip_prediction=clip_prediction,
                        noise_scale=noise_scale,
                        dynamic_thresholding=dynamic_thresholding,
                    )

                # 7. VAE Decode into original index locations
                # Decode into PIL images
                if pixel_sampling:
                    for j, img_t in enumerate(latents):
                        orig_idx = batch_indices[j]
                        # Map [-1, 1] normalized RGB back to uint8
                        img = (img_t.to(torch.float32) / 2.0 + 0.5).clamp(0, 1)
                        img = img.cpu().permute(1, 2, 0).numpy()
                        img = (img * 255).round().astype("uint8")
                        all_images[orig_idx] = Image.fromarray(img)
                else:
                    vae_dtype = next(vae.parameters()).dtype
                    num_latents = latents.shape[0]

                    for v_start in range(0, num_latents, vae_batch_size):
                        v_end = min(v_start + vae_batch_size, num_latents)
                        chunk = latents[v_start:v_end]
                        raw_lat = (chunk.to(torch.float32) * vae_std) + vae_mean

                        with torch.autocast(
                            device_type="cuda",
                            dtype=autocast_dtype,
                            enabled=True,
                        ):
                            decoded = vae.decode(raw_lat.to(vae_dtype)).sample

                        # Convert to uint8 on GPU to minimize PCIe host transfer
                        decoded = (decoded.to(torch.float32) / 2.0 + 0.5).clamp(0, 1)
                        decoded_np = (
                            (decoded.permute(0, 2, 3, 1) * 255.0)
                            .round()
                            .to(torch.uint8)
                            .cpu()
                            .numpy()
                        )

                        for k in range(v_end - v_start):
                            orig_idx = batch_indices[v_start + k]
                            all_images[orig_idx] = Image.fromarray(decoded_np[k])

    # vae.to("cpu")

    return [all_images[k] for k in range(total_samples)]
