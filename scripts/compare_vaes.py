import argparse
import io
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
from torchvision.transforms import v2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.streaming_dataset import StreamingImageDataset
from src.models.autoencoder_kl_mage import AutoencoderKLMage
from diffusers import AutoencoderKL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _preprocess_pil(img: Image.Image, res: int) -> torch.Tensor:
    w, h = img.size
    scale = res / min(w, h)
    nw, nh = max(res, int(round(w * scale))), max(res, int(round(h * scale)))
    img = img.resize((nw, nh), Image.Resampling.BICUBIC)
    left, top = (nw - res) // 2, (nh - res) // 2
    img = img.crop((left, top, left + res, top + res))
    tfm = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    return tfm(img)


def load_images(
    image_dir: str | None,
    config_path: str | None,
    num_images: int,
    resolution: int,
) -> torch.Tensor:
    imgs: List[torch.Tensor] = []
    if image_dir is not None:
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        paths = sorted(
            p for p in Path(image_dir).rglob("*") if p.suffix.lower() in exts
        )[:num_images]
        if not paths:
            raise FileNotFoundError(f"No images found in {image_dir}")
        for p in paths:
            with Image.open(p) as im:
                imgs.append(_preprocess_pil(im.convert("RGB"), resolution))
        return torch.stack(imgs, dim=0)

    if config_path is None:
        raise ValueError("Provide either --image_dir or --config.")

    cfg = OmegaConf.load(config_path)
    ds = StreamingImageDataset(
        dataset_name=cfg.data.streaming_dataset_name,
        dataset_path=cfg.data.get("dataset_path", None),
        resolution=resolution,
        is_latent=False,
        low_ram=True,
    )
    for sample in ds.iter_raw():
        raw = sample.get("image") or sample.get("bytes")
        if isinstance(raw, bytes):
            im = Image.open(io.BytesIO(raw)).convert("RGB")
        else:
            im = raw.convert("RGB")
        imgs.append(_preprocess_pil(im, resolution))
        if len(imgs) >= num_images:
            break

    if not imgs:
        raise RuntimeError("No images yielded from StreamingImageDataset.")
    return torch.stack(imgs, dim=0)


@torch.no_grad()
def _encode(
    vae: torch.nn.Module,
    x: torch.Tensor,
    use_mode: bool,
    autocast_dtype: torch.dtype,
) -> torch.Tensor:
    vae_dtype = next(vae.parameters()).dtype
    with torch.autocast(
        device_type=x.device.type,
        dtype=autocast_dtype,
        enabled=(x.device.type == "cuda"),
    ):
        enc = vae.encode(x.to(vae_dtype))
        dist = getattr(enc, "latent_dist", enc)
        return dist.mode() if use_mode else dist.sample()


@torch.no_grad()
def _decode(
    vae: torch.nn.Module,
    z: torch.Tensor,
    autocast_dtype: torch.dtype,
) -> torch.Tensor:
    vae_dtype = next(vae.parameters()).dtype
    with torch.autocast(
        device_type=z.device.type,
        dtype=autocast_dtype,
        enabled=(z.device.type == "cuda"),
    ):
        return vae.decode(z.to(vae_dtype)).sample


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a.float(), b.float()).item()
    return 10.0 * math.log10(4.0 / max(mse, 1e-10))


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    fa = a.float().reshape(a.shape[0], -1)
    fb = b.float().reshape(b.shape[0], -1)
    fa = fa - fa.mean(dim=1, keepdim=True)
    fb = fb - fb.mean(dim=1, keepdim=True)
    num = (fa * fb).sum(dim=1)
    den = fa.norm(dim=1) * fb.norm(dim=1) + 1e-12
    return float((num / den).mean().item())


def save_grid(rows: List[torch.Tensor], out_path: Path, max_cols: int = 8) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cols = min(max_cols, rows[0].shape[0])
    _, _, h, w = rows[0].shape
    grid = Image.new("RGB", (n_cols * w, len(rows) * h))
    for r_idx, tensor in enumerate(rows):
        u8 = (
            ((tensor[:n_cols].clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0)
            .round()
            .to(torch.uint8)
            .cpu()
            .permute(0, 2, 3, 1)
            .numpy()
        )
        for c_idx in range(n_cols):
            grid.paste(Image.fromarray(u8[c_idx]), (c_idx * w, r_idx * h))
    grid.save(out_path)
    logging.info(f"Saved visual grid to {out_path}")


@torch.no_grad()
def benchmark_vae(
    name: str,
    vae: torch.nn.Module,
    sample_img: torch.Tensor,
    autocast_dtype: torch.dtype,
    warmup: int,
    runs: int,
) -> Dict[str, float]:
    lat = _encode(vae, sample_img, True, autocast_dtype)

    def _measure(fn, arg):
        for _ in range(warmup):
            fn(arg)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(arg.device)
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        for _ in range(runs):
            fn(arg)
        t1.record()
        torch.cuda.synchronize()
        ms = t0.elapsed_time(t1) / runs
        vram_gib = torch.cuda.max_memory_allocated(arg.device) / (1024**3)
        return ms, vram_gib

    enc_ms, enc_mem = _measure(
        lambda x: _encode(vae, x, True, autocast_dtype), sample_img
    )
    dec_ms, dec_mem = _measure(lambda z: _decode(vae, z, autocast_dtype), lat)
    logging.info(
        f"[{name}] encode: {enc_ms:.2f} ms ({enc_mem:.2f} GiB) | "
        f"decode: {dec_ms:.2f} ms ({dec_mem:.2f} GiB)"
    )
    return {
        "encode_ms": enc_ms,
        "encode_peak_gib": enc_mem,
        "decode_ms": dec_ms,
        "decode_peak_gib": dec_mem,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare Flux.2 VAE and MageFlow VAE latents/speed."
    )
    parser.add_argument(
        "--flux_vae_id",
        type=str,
        default="kaiyuyue/FLUX.2-dev-vae",
        help="HF model ID or local path for Flux.2 VAE.",
    )
    parser.add_argument("--flux_subfolder", type=str, default=None)
    parser.add_argument(
        "--mage_vae_id",
        type=str,
        default="mage-flow-community/Mage-Flow",
        help="HF model ID or local path for MageFlow VAE.",
    )
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--num_images", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--sample_posterior", action="store_true")
    parser.add_argument("--compile_vae", action="store_true")
    parser.add_argument("--warmup_runs", type=int, default=3)
    parser.add_argument("--bench_runs", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default="results/vae_compare")
    parser.add_argument(
        "--flux_bn_source",
        type=str,
        default=None,
        help="Flux.2 VAE ID for BN stats (defaults to --flux_vae_id).",
    )
    parser.add_argument(
        "--no_flux_bn",
        action="store_true",
        help="Disable injecting Flux.2 BN stats into MageFlow VAE.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPE_MAP[args.dtype.lower()]
    use_mode = not args.sample_posterior

    images = load_images(args.image_dir, args.config, args.num_images, args.resolution)
    logging.info(f"Loaded {images.shape[0]} images at {args.resolution}px.")

    bn_src = None if args.no_flux_bn else (args.flux_bn_source or args.flux_vae_id)
    bn_sub = None if args.no_flux_bn else args.flux_subfolder
    mage_vae = AutoencoderKLMage.from_pretrained(
        args.mage_vae_id,
        subfolder="vae",
        torch_dtype=dtype,
        flux_bn_source=bn_src,
        flux_bn_subfolder=bn_sub,
    ).eval()
    flux_vae = AutoencoderKL.from_pretrained(
        args.flux_vae_id,
        torch_dtype=dtype,
        cache_dir=None,  # f"{models_path}/vae",
    ).eval()
    mage_vae.to(device)
    flux_vae.to(device)

    flux_lats, mage_lats = [], []
    flux_recs, mage_recs = [], []
    f2m_recs, m2f_recs = [], []

    for i in range(0, images.shape[0], args.batch_size):
        batch = images[i : i + args.batch_size].to(device)
        z_f = _encode(flux_vae, batch, use_mode, dtype)
        z_m = _encode(mage_vae, batch, use_mode, dtype)
        if z_f.shape != z_m.shape:
            raise ValueError(
                f"Latent shape mismatch: Flux {z_f.shape} vs Mage {z_m.shape}"
            )

        flux_lats.append(z_f.float().cpu())
        mage_lats.append(z_m.float().cpu())
        flux_recs.append(_decode(flux_vae, z_f, dtype).float().cpu())
        mage_recs.append(_decode(mage_vae, z_m, dtype).float().cpu())
        f2m_recs.append(_decode(mage_vae, z_f, dtype).float().cpu())
        m2f_recs.append(_decode(flux_vae, z_m, dtype).float().cpu())

    gt = images.float().cpu()
    z_flux = torch.cat(flux_lats, dim=0)
    z_mage = torch.cat(mage_lats, dim=0)
    rec_flux = torch.cat(flux_recs, dim=0)
    rec_mage = torch.cat(mage_recs, dim=0)
    rec_f2m = torch.cat(f2m_recs, dim=0)
    rec_m2f = torch.cat(m2f_recs, dim=0)

    metrics = {
        "flux_vae_id": args.flux_vae_id,
        "mage_vae_id": args.mage_vae_id,
        "resolution": args.resolution,
        "batch_size": args.batch_size,
        "latent_shape": list(z_flux.shape[1:]),
        "latent_pearson_r": _pearson(z_flux, z_mage),
        "latent_cosine_sim": float(
            F.cosine_similarity(z_flux.flatten(1), z_mage.flatten(1), dim=1).mean()
        ),
        "latent_mse": float(F.mse_loss(z_flux, z_mage).item()),
        "latent_mae": float(F.l1_loss(z_flux, z_mage).item()),
        "flux_mean_std": [float(z_flux.mean()), float(z_flux.std())],
        "mage_mean_std": [float(z_mage.mean()), float(z_mage.std())],
        "psnr_gt_vs_flux": _psnr(gt, rec_flux),
        "psnr_gt_vs_mage": _psnr(gt, rec_mage),
        "psnr_gt_vs_mage_dec_flux_enc": _psnr(gt, rec_f2m),
        "psnr_gt_vs_flux_dec_mage_enc": _psnr(gt, rec_m2f),
        "psnr_flux_vs_mage_recon": _psnr(rec_flux, rec_mage),
        "mse_gt_vs_flux": float(F.mse_loss(gt, rec_flux).item()),
        "mse_gt_vs_mage": float(F.mse_loss(gt, rec_mage).item()),
        "mse_gt_vs_mage_dec_flux_enc": float(F.mse_loss(gt, rec_f2m).item()),
    }

    if device.type == "cuda":
        bench_bs = min(args.batch_size, images.shape[0])
        bench_img = images[:bench_bs].to(device)
        metrics["bench_flux"] = benchmark_vae(
            "Flux.2",
            flux_vae,
            bench_img,
            dtype,
            args.warmup_runs,
            args.bench_runs,
        )
        metrics["bench_mage"] = benchmark_vae(
            "MageFlow",
            mage_vae,
            bench_img,
            dtype,
            args.warmup_runs,
            args.bench_runs,
        )
        if args.compile_vae and hasattr(torch, "compile"):
            flux_vae.encode = torch.compile(flux_vae.encode)
            flux_vae.decode = torch.compile(flux_vae.decode)
            mage_vae.encode = torch.compile(mage_vae.encode)
            mage_vae.decode = torch.compile(mage_vae.decode)
            metrics["bench_flux_compiled"] = benchmark_vae(
                "Flux.2 (compiled)",
                flux_vae,
                bench_img,
                dtype,
                args.warmup_runs,
                args.bench_runs,
            )
            metrics["bench_mage_compiled"] = benchmark_vae(
                "MageFlow (compiled)",
                mage_vae,
                bench_img,
                dtype,
                args.warmup_runs,
                args.bench_runs,
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_grid([gt, rec_flux, rec_mage, rec_f2m], out_dir / "comparison_grid.png")
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    logging.info("Comparison Summary:\n" + json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
