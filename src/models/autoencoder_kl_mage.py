import json
import math
import os
from functools import lru_cache
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.autoencoders.vae import (
    DecoderOutput,
    DiagonalGaussianDistribution,
)
from diffusers.models.modeling_outputs import AutoencoderKLOutput
from diffusers.models.modeling_utils import ModelMixin
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file


def _load_flux_bn_from_source(
    source: str, subfolder: Optional[str] = None
) -> tuple[List[float], List[float]]:
    """Reads only 128-ch BN stats from a Flux.2 VAE safetensors file."""
    if os.path.isdir(source):
        base = os.path.join(source, subfolder) if subfolder else source
        ckpt = os.path.join(base, "diffusion_pytorch_model.safetensors")
        cfg_p = os.path.join(base, "config.json")
    else:
        ckpt = hf_hub_download(
            repo_id=source,
            filename="diffusion_pytorch_model.safetensors",
            subfolder=subfolder,
        )
        cfg_p = hf_hub_download(
            repo_id=source,
            filename="config.json",
            subfolder=subfolder,
        )

    with open(cfg_p, "r", encoding="utf-8") as f:
        eps = float(json.load(f).get("batch_norm_eps", 1e-4))

    with safe_open(ckpt, framework="pt", device="cpu") as f:
        mean = f.get_tensor("bn.running_mean").float()
        var = f.get_tensor("bn.running_var").float()

    std = torch.sqrt(var + eps)
    return mean.tolist(), std.tolist()


def _nonlinearity(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _normalize(in_channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


def _modulate(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    if x.dim() == 4:
        b, c = x.shape[:2]
        return x * (1 + scale.view(b, c, 1, 1)) + shift.view(b, c, 1, 1)
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class LayerNorm2d(nn.LayerNorm):
    def __init__(self, num_channels: int, eps: float = 1e-6, affine=True):
        super().__init__(num_channels, eps=eps, elementwise_affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep NCHW contiguous to avoid slow cuDNN channels_last path.
        x = x.permute(0, 2, 3, 1).contiguous()
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2).contiguous()


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.variance_epsilon)
        return self.weight * x.to(in_dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_embed_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_embed_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.freq_embed_size = freq_embed_size

    @staticmethod
    def timestep_embedding(
        t: torch.Tensor, dim: int, max_period: int = 10000
    ) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
        ).to(t.device)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = self.timestep_embedding(t, self.freq_embed_size)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class BottleneckPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 16,
        in_chans: int = 3,
        pca_dim: int = 128,
        embed_dim: int = 384,
        bias: bool = True,
    ):
        super().__init__()
        self.proj1 = nn.Conv2d(
            in_chans, pca_dim, patch_size, stride=patch_size, bias=False
        )
        self.proj2 = nn.Conv2d(pca_dim + embed_dim, embed_dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.proj2(torch.cat([self.proj1(x), cond], dim=1))


class _ConstAdaLN(nn.Module):
    def __init__(self, modulation: torch.Tensor):
        super().__init__()
        self.register_buffer("modulation", modulation.detach().clone())

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        b = c.shape[0]
        if self.modulation.shape[0] != b:
            return self.modulation.expand(b, *self.modulation.shape[1:])
        return self.modulation


class DiCoBlock(nn.Module):
    def __init__(self, hidden_size: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.conv1 = nn.Conv2d(hidden_size, hidden_size, 1, bias=True)
        self.conv2 = nn.Conv2d(
            hidden_size,
            hidden_size,
            3,
            padding=1,
            groups=hidden_size,
            bias=True,
        )
        self.conv3 = nn.Conv2d(hidden_size, hidden_size, 1, bias=True)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_size, hidden_size, 1, bias=True),
            nn.Sigmoid(),
        )
        ffn = int(mlp_ratio * hidden_size)
        self.conv4 = nn.Conv2d(hidden_size, ffn, 1, bias=True)
        self.conv5 = nn.Conv2d(ffn, hidden_size, 1, bias=True)
        self.norm1 = LayerNorm2d(hidden_size, affine=False)
        self.norm2 = LayerNorm2d(hidden_size, affine=False)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, inp: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        mods = self.adaLN_modulation(c).chunk(6, dim=1)
        shift_m, scale_m, gate_m, shift_mlp, scale_mlp, gate_mlp = mods
        x = _modulate(self.norm1(inp), shift_m, scale_m)
        x = F.gelu(self.conv2(self.conv1(x)))
        x = x * self.ca(x)
        x = self.conv3(x)
        x = inp + gate_m[..., None, None] * x
        h = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        return x + gate_mlp[..., None, None] * self.conv5(F.gelu(self.conv4(h)))


class _EncoderDiCoBlock(nn.Module):
    def __init__(self, hidden_size: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.conv1 = nn.Conv2d(hidden_size, hidden_size, 1, bias=True)
        self.conv2 = nn.Conv2d(
            hidden_size,
            hidden_size,
            3,
            padding=1,
            groups=hidden_size,
            bias=True,
        )
        self.conv3 = nn.Conv2d(hidden_size, hidden_size, 1, bias=True)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_size, hidden_size, 1, bias=True),
            nn.Sigmoid(),
        )
        ffn = int(mlp_ratio * hidden_size)
        self.conv4 = nn.Conv2d(hidden_size, ffn, 1, bias=True)
        self.conv5 = nn.Conv2d(ffn, hidden_size, 1, bias=True)
        self.norm1 = LayerNorm2d(hidden_size, affine=True)
        self.norm2 = LayerNorm2d(hidden_size, affine=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = F.gelu(self.conv2(self.conv1(x)))
        x = x * self.ca(x)
        x = inp + self.conv3(x)
        return x + self.conv5(F.gelu(self.conv4(self.norm2(x))))


class NerfEmbedder(nn.Module):
    def __init__(self, in_channels: int, hidden_size_input: int, max_freqs: int = 8):
        super().__init__()
        self.max_freqs = max_freqs
        self.embedder = nn.Sequential(
            nn.Linear(in_channels + max_freqs**2, hidden_size_input, bias=True),
        )

    @lru_cache(maxsize=16)
    def fetch_pos(self, patch_size: int, device, dtype) -> torch.Tensor:
        pos = torch.linspace(0, 1, patch_size, device=device, dtype=dtype)
        pos_y, pos_x = torch.meshgrid(pos, pos, indexing="ij")
        pos_x = pos_x.reshape(-1, 1, 1)
        pos_y = pos_y.reshape(-1, 1, 1)
        freqs = torch.linspace(
            0, self.max_freqs, self.max_freqs, dtype=dtype, device=device
        )
        fx = freqs[None, :, None]
        fy = freqs[None, None, :]
        coeffs = (1 + fx * fy) ** -1
        dct_x = torch.cos(pos_x * fx * torch.pi)
        dct_y = torch.cos(pos_y * fy * torch.pi)
        return (dct_x * dct_y * coeffs).view(1, -1, self.max_freqs**2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, p2, _ = x.shape
        ps = int(p2**0.5)
        dct = self.fetch_pos(ps, x.device, x.dtype).expand(b, -1, -1)
        return self.embedder(torch.cat([x, dct], dim=-1))


class _MLPResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = self.in_ln(x) * (1 + scale) + shift
        return x + gate * self.mlp(h)


class SimpleMLPAdaLN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        z_channels: int,
        num_res_blocks: int,
        patch_size: int,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.cond_embed = nn.Linear(z_channels, patch_size**2 * model_channels)
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.res_blocks = nn.ModuleList(
            [_MLPResBlock(model_channels) for _ in range(num_res_blocks)]
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        c = self.cond_embed(c).reshape(c.shape[0], self.patch_size**2, -1)
        for block in self.res_blocks:
            x = block(x, c)
        return x


class ResnetBlock(nn.Module):
    def __init__(self, *, in_channels: int, out_channels: Optional[int] = None):
        super().__init__()
        out_channels = out_channels or in_channels
        self.norm1 = _normalize(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = _normalize(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.nin_shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(_nonlinearity(self.norm1(x)))
        h = self.conv2(_nonlinearity(self.norm2(h)))
        return self.nin_shortcut(x) + h


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int, patch_size: int = 32):
        super().__init__()
        self.patch_size = patch_size
        self.norm = _normalize(in_channels)
        self.q = nn.Conv2d(in_channels, in_channels, 1)
        self.k = nn.Conv2d(in_channels, in_channels, 1)
        self.v = nn.Conv2d(in_channels, in_channels, 1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_ = self.norm(x)
        q, k, v = self.q(h_), self.k(h_), self.v(h_)
        d = self.patch_size
        b, c, h, w = q.shape
        pad_h = (d - h % d) % d
        pad_w = (d - w % d) % d
        if pad_h or pad_w:
            q = F.pad(q, (0, pad_w, 0, pad_h), mode="replicate")
            k = F.pad(k, (0, pad_w, 0, pad_h), mode="replicate")
            v = F.pad(v, (0, pad_w, 0, pad_h), mode="replicate")
        _, _, h_p, w_p = q.shape
        nph, npw = h_p // d, w_p // d
        np_ = nph * npw

        def to_p(t: torch.Tensor) -> torch.Tensor:
            return (
                t.reshape(b, c, nph, d, npw, d)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(b * np_, c, d * d)
            )

        q, k, v = to_p(q), to_p(k), to_p(v)
        w_ = torch.bmm(q.permute(0, 2, 1), k) * (c**-0.5)
        w_ = F.softmax(w_, dim=2).permute(0, 2, 1)
        out = (
            torch.bmm(v, w_)
            .reshape(b, nph, npw, c, d, d)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(b, c, h_p, w_p)
        )
        if pad_h or pad_w:
            out = out[:, :, :h, :w]
        return x + self.proj_out(out)


class _Decoder(nn.Module):
    def __init__(self, out_ch: int = 384, z_ch: int = 128):
        super().__init__()
        self.conv_in = nn.Conv2d(z_ch, out_ch, 3, stride=1, padding=1)
        self.block = nn.Sequential(
            ResnetBlock(in_channels=out_ch, out_channels=out_ch),
            AttnBlock(out_ch, patch_size=32),
            ResnetBlock(in_channels=out_ch, out_channels=out_ch),
            AttnBlock(out_ch, patch_size=32),
            ResnetBlock(in_channels=out_ch, out_channels=out_ch),
        )
        self.norm_out = _normalize(out_ch)
        self.conv_out = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.block(self.conv_in(z))
        return self.conv_out(_nonlinearity(self.norm_out(h)))


class _DConvEncoder(nn.Module):
    def __init__(
        self,
        z_ch: int = 128,
        hidden_size: int = 384,
        num_blocks: int = 21,
        patch_size: int = 16,
        mlp_ratio: float = 4.0,
        head_size: int = 768,
        num_head_blocks: int = 2,
    ):
        super().__init__()
        self.z_ch = z_ch
        self.patch_size = patch_size
        self.patch_cond_embed = nn.Conv2d(
            3, head_size, patch_size, stride=patch_size, bias=True
        )
        self.head_blocks = nn.ModuleList(
            [
                _EncoderDiCoBlock(head_size, mlp_ratio=mlp_ratio)
                for _ in range(num_head_blocks)
            ]
        )
        self.proj_down = nn.Conv2d(head_size, hidden_size, 1, bias=True)
        self.z_proj = nn.Conv2d(z_ch, hidden_size, 1, bias=True)
        self.fuse_proj = nn.Conv2d(hidden_size * 2, hidden_size, 1, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.blocks = nn.ModuleList(
            [DiCoBlock(hidden_size, mlp_ratio=mlp_ratio) for _ in range(num_blocks)]
        )
        self.norm_out = LayerNorm2d(hidden_size)
        self.proj_out = nn.Conv2d(hidden_size, z_ch * 2, 1, bias=True)

    def forward_pred(
        self, z_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        cond = self.patch_cond_embed(y)
        for block in self.head_blocks:
            cond = block(cond)
        cond = self.proj_down(cond)
        s = self.fuse_proj(torch.cat([cond, self.z_proj(z_t)], dim=1))
        c = self.t_embedder(t.view(-1))
        for block in self.blocks:
            s = block(s, c)
        return self.proj_out(self.norm_out(s))


class _DConvDenoiser(nn.Module):
    def __init__(
        self,
        patch_size: int = 16,
        in_channels: int = 3,
        hidden_size: int = 384,
        hidden_size_x: int = 32,
        mlp_ratio: float = 4.0,
        num_blocks: int = 24,
        num_cond_blocks: int = 21,
        bottleneck_dim: int = 128,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder_x = nn.Conv2d(hidden_size, hidden_size_x * patch_size**2, 1)
        self.x_embedder = NerfEmbedder(
            in_channels + hidden_size_x, hidden_size_x, max_freqs=8
        )
        self.s_embedder = BottleneckPatchEmbed(
            patch_size, in_channels, bottleneck_dim, hidden_size, bias=True
        )
        self.blocks = nn.ModuleList(
            [
                DiCoBlock(hidden_size, mlp_ratio=mlp_ratio)
                for _ in range(num_cond_blocks)
            ]
        )
        self.dec_net = SimpleMLPAdaLN(
            in_channels=hidden_size_x,
            model_channels=hidden_size_x,
            out_channels=in_channels,
            z_channels=hidden_size,
            num_res_blocks=num_blocks - num_cond_blocks,
            patch_size=patch_size,
        )
        self.final_norm = RMSNorm(hidden_size_x)
        self.final_linear = nn.Linear(hidden_size_x, in_channels, bias=True)
        self.y_embedder_decoder = _Decoder(out_ch=hidden_size, z_ch=bottleneck_dim)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        b, _, h, w = x.shape
        c = self.t_embedder(t.view(-1))
        s = self.s_embedder(x, cond)
        for block in self.blocks:
            s = block(s, c)
        length = s.shape[-2] * s.shape[-1]
        s = s.permute(0, 2, 3, 1).reshape(b, length, self.hidden_size)

        p2 = self.patch_size**2
        x_unf = F.unfold(x, kernel_size=self.patch_size, stride=self.patch_size)

        if chunk_size is None or chunk_size >= length:
            x_cat = torch.cat([x_unf, self.y_embedder_x(cond).flatten(2)], dim=1)
            x_cat = x_cat.reshape(b, -1, p2, length).permute(0, 3, 2, 1).flatten(0, 1)
            out = self.final_linear(
                self.final_norm(
                    self.dec_net(
                        self.x_embedder(x_cat),
                        s.reshape(-1, self.hidden_size),
                    )
                )
            )
            out = out.transpose(1, 2).reshape(b, length, -1)
            return F.fold(
                out.transpose(1, 2).contiguous(),
                (h, w),
                kernel_size=self.patch_size,
                stride=self.patch_size,
            )

        cond_flat = cond.flatten(2)
        out_cols = x_unf.new_empty(b, 3 * p2, length)
        for i0 in range(0, length, chunk_size):
            i1 = min(i0 + chunk_size, length)
            n = i1 - i0
            yx = self.y_embedder_x(cond_flat[:, :, i0:i1].unsqueeze(-1)).squeeze(-1)
            xc = torch.cat([x_unf[:, :, i0:i1], yx], dim=1)
            xc = xc.reshape(b, -1, p2, n).permute(0, 3, 2, 1).flatten(0, 1)
            xc = self.dec_net(
                self.x_embedder(xc), s[:, i0:i1].reshape(-1, self.hidden_size)
            )
            xc = self.final_linear(self.final_norm(xc))
            out_cols[:, :, i0:i1] = (
                xc.transpose(1, 2).reshape(b, n, -1).permute(0, 2, 1)
            )
        return F.fold(
            out_cols,
            (h, w),
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )


class AutoencoderKLMage(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(
        self,
        latent_channels: int = 32,
        downsample_factor: int = 8,
        code_channels: int = 128,
        code_downsample_factor: int = 16,
        flux_bn_mean: Optional[List[float]] = None,
        flux_bn_std: Optional[List[float]] = None,
        decode_chunk_size: Optional[int] = 4096,
        folded: bool = False,
    ):
        super().__init__()
        self.encoder = _DConvEncoder(z_ch=code_channels)
        self.decoder = _DConvDenoiser(bottleneck_dim=code_channels)
        self.use_tiling = False
        self.use_slicing = False

        if folded:
            for mod in (self.encoder, self.decoder):
                for child in mod.modules():
                    if isinstance(child, DiCoBlock):
                        out_dim = child.adaLN_modulation[1].out_features
                        child.adaLN_modulation = _ConstAdaLN(torch.zeros(1, out_dim))

        if flux_bn_mean is not None and flux_bn_std is not None:
            mean = torch.tensor(flux_bn_mean, dtype=torch.float32).view(1, -1, 1, 1)
            std = torch.tensor(flux_bn_std, dtype=torch.float32).view(1, -1, 1, 1)
            self.register_buffer("bn_mean", mean, persistent=False)
            self.register_buffer("bn_std", std, persistent=False)
            self.register_buffer("bn_2logstd", 2.0 * std.log(), persistent=False)
        else:
            self.register_buffer("bn_mean", None, persistent=False)
            self.register_buffer("bn_std", None, persistent=False)
            self.register_buffer("bn_2logstd", None, persistent=False)

    def set_flux_bn_stats(
        self, flux_bn_mean: List[float], flux_bn_std: List[float]
    ) -> None:
        """Sets 128-channel Flux.2 BN stats for latent space alignment."""
        mean = torch.tensor(flux_bn_mean, dtype=torch.float32).view(1, -1, 1, 1)
        std = torch.tensor(flux_bn_std, dtype=torch.float32).view(1, -1, 1, 1)
        self.register_buffer("bn_mean", mean, persistent=False)
        self.register_buffer("bn_std", std, persistent=False)
        self.register_buffer("bn_2logstd", 2.0 * std.log(), persistent=False)
        self.register_to_config(
            latent_channels=32,
            downsample_factor=8,
            flux_bn_mean=flux_bn_mean,
            flux_bn_std=flux_bn_std,
        )

    @staticmethod
    def _patchify_latents(latents: torch.Tensor) -> torch.Tensor:
        b, c, h, w = latents.shape
        latents = latents.view(b, c, h // 2, 2, w // 2, 2)
        latents = latents.permute(0, 1, 3, 5, 2, 4)
        return latents.reshape(b, c * 4, h // 2, w // 2)

    @staticmethod
    def _unpatchify_latents(latents: torch.Tensor) -> torch.Tensor:
        b, c, h, w = latents.shape
        latents = latents.reshape(b, c // 4, 2, 2, h, w)
        latents = latents.permute(0, 1, 4, 2, 5, 3)
        return latents.reshape(b, c // 4, h * 2, w * 2)

    def encode(
        self,
        x: torch.Tensor,
        return_dict: bool = True,
        native_latents: bool = False,
    ):
        if x.ndim == 3:
            x = x.unsqueeze(0)

        ds = self.config.code_downsample_factor
        b, _, h, w = x.shape
        if h % ds or w % ds:
            raise ValueError(f"H, W must be multiples of {ds}, got {h}x{w}")

        z_t = torch.zeros(
            b,
            self.config.code_channels,
            h // ds,
            w // ds,
            device=x.device,
            dtype=x.dtype,
        )
        t = torch.zeros(b, device=x.device, dtype=x.dtype)
        out = self.encoder.forward_pred(z_t, t, x)
        mean = out[:, : self.config.code_channels]
        logvar = out[:, self.config.code_channels :].clamp(min=-20.0, max=10.0)

        # Emit native (128, H/16, W/16) only when requested or BN stats missing.
        if native_latents or self.bn_mean is None:
            moments = torch.cat([mean, logvar], dim=1)
            posterior = DiagonalGaussianDistribution(moments)
            return (
                AutoencoderKLOutput(latent_dist=posterior)
                if return_dict
                else (posterior,)
            )

        mean = mean * self.bn_std.to(mean.dtype) + self.bn_mean.to(mean.dtype)
        logvar = logvar + self.bn_2logstd.to(logvar.dtype)
        moments = torch.cat(
            [self._unpatchify_latents(mean), self._unpatchify_latents(logvar)],
            dim=1,
        )
        posterior = DiagonalGaussianDistribution(moments)
        return (
            AutoencoderKLOutput(latent_dist=posterior) if return_dict else (posterior,)
        )

    def decode(self, z: torch.Tensor, return_dict: bool = True):
        # Accept both native 128ch (H/16) and Flux.2 32ch (H/8) latents.
        if z.shape[1] == self.config.code_channels:
            cond = self.decoder.y_embedder_decoder(z)
            b, _, h_lat, w_lat = z.shape
            h = h_lat * self.config.code_downsample_factor
            w = w_lat * self.config.code_downsample_factor
        elif z.shape[1] == 32:
            z_p = self._patchify_latents(z)
            if self.bn_mean is not None:
                z_p = (z_p - self.bn_mean.to(z_p.dtype)) / self.bn_std.to(z_p.dtype)
            cond = self.decoder.y_embedder_decoder(z_p)
            b = z.shape[0]
            h = z_p.shape[2] * self.config.code_downsample_factor
            w = z_p.shape[3] * self.config.code_downsample_factor
        else:
            raise ValueError(
                f"Unexpected channels: {z.shape[1]}, expected 32 or "
                f"{self.config.code_channels}"
            )

        noise = torch.zeros(b, 3, h, w, device=z.device, dtype=z.dtype)
        t = torch.zeros(b, device=z.device, dtype=z.dtype)
        sample = self.decoder.forward(
            noise, t, cond, chunk_size=self.config.decode_chunk_size
        )
        return DecoderOutput(sample=sample) if return_dict else (sample,)

    def forward(self, sample: torch.Tensor, return_dict: bool = True):
        z = self.encode(sample, return_dict=False)[0].mode()
        return self.decode(z, return_dict=return_dict)

    @torch.no_grad()
    def fold_adaln(self):
        """Constant-folds adaLN MLPs at t=0 in fp32 to avoid overhead."""
        if self.config.folded:
            return
        p = next(self.parameters())
        for mod in (self.encoder, self.decoder):
            t = torch.zeros(1, device=p.device, dtype=torch.float32)
            c = mod.t_embedder.float()(t)
            for child in mod.modules():
                if isinstance(child, DiCoBlock) and not isinstance(
                    child.adaLN_modulation, _ConstAdaLN
                ):
                    child.adaLN_modulation = _ConstAdaLN(
                        child.adaLN_modulation.float()(c).to(p.dtype)
                    )
            mod.t_embedder.to(p.dtype)
        self.register_to_config(folded=True)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *args,
        subfolder: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        fold_adaln: bool = True,
        cache_dir: Optional[str] = "models/mage_vae",
        flux_bn_source: Optional[str] = None,
        flux_bn_subfolder: Optional[str] = None,
        **kwargs,
    ):
        if os.path.isdir(pretrained_model_name_or_path):
            base_dir = (
                os.path.join(pretrained_model_name_or_path, subfolder)
                if subfolder
                else pretrained_model_name_or_path
            )
            ckpt_path = os.path.join(base_dir, "diffusion_pytorch_model.safetensors")
            cfg_path = os.path.join(base_dir, "config.json")
        else:
            ckpt_path = hf_hub_download(
                repo_id=pretrained_model_name_or_path,
                filename="diffusion_pytorch_model.safetensors",
                subfolder=subfolder,
                cache_dir=cache_dir,
            )
            cfg_path = hf_hub_download(
                repo_id=pretrained_model_name_or_path,
                filename="config.json",
                subfolder=subfolder,
                cache_dir=cache_dir,
            )

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        sd = load_file(ckpt_path, device="cpu")

        flux_bn_mean = cfg.get("flux_bn_mean", None)
        flux_bn_std = cfg.get("flux_bn_std", None)

        # Ignore uninitialized (mean=0, var=1) BN buffers in Mage-Flow ckpt.
        bn_mean_key = "pipeline.y_embedder.encoder.bn.running_mean"
        bn_var_key = "pipeline.y_embedder.encoder.bn.running_var"
        if flux_bn_mean is None and bn_mean_key in sd and bn_var_key in sd:
            m = sd[bn_mean_key].float()
            v = sd[bn_var_key].float()
            is_trivial = torch.allclose(m, torch.zeros_like(m)) and (
                torch.allclose(v, torch.ones_like(v))
            )
            if not is_trivial:
                flux_bn_mean = m.tolist()
                flux_bn_std = torch.sqrt(v + 1e-4).tolist()

        if flux_bn_mean is None and flux_bn_source is not None:
            flux_bn_mean, flux_bn_std = _load_flux_bn_from_source(
                flux_bn_source, subfolder=flux_bn_subfolder
            )

        has_bn = flux_bn_mean is not None and flux_bn_std is not None
        latent_ch = 32 if has_bn else cfg.get("latent_channels", 128)
        ds_factor = 8 if has_bn else cfg.get("downsample_factor", 16)

        model = cls(
            latent_channels=latent_ch,
            downsample_factor=ds_factor,
            code_channels=cfg.get("code_channels", 128),
            code_downsample_factor=cfg.get("code_downsample_factor", 16),
            flux_bn_mean=flux_bn_mean,
            flux_bn_std=flux_bn_std,
            decode_chunk_size=cfg.get("decode_chunk_size", 4096),
            folded=cfg.get("folded", False),
        )

        new_sd = {}
        for k, v in sd.items():
            if k.startswith("student.dconv_encoder."):
                new_sd["encoder." + k[len("student.dconv_encoder.") :]] = v
            elif k.startswith("pipeline."):
                nk = k[len("pipeline.") :]
                if nk.startswith("y_embedder.encoder.") or nk.startswith(
                    "y_embedder.bottleneck."
                ):
                    continue
                if nk.startswith("final_layer.norm."):
                    nk = "final_norm." + nk[len("final_layer.norm.") :]
                elif nk.startswith("final_layer.linear."):
                    nk = "final_linear." + nk[len("final_layer.linear.") :]
                elif nk.startswith("y_embedder.decoder."):
                    nk = "y_embedder_decoder." + nk[len("y_embedder.decoder.") :]
                new_sd["decoder." + nk] = v
            else:
                nk = k
                if nk.startswith("decoder.final_layer.norm."):
                    nk = "decoder.final_norm." + nk[len("decoder.final_layer.norm.") :]
                elif nk.startswith("decoder.final_layer.linear."):
                    nk = (
                        "decoder.final_linear."
                        + nk[len("decoder.final_layer.linear.") :]
                    )
                elif nk.startswith("decoder.y_embedder.decoder."):
                    nk = (
                        "decoder.y_embedder_decoder."
                        + nk[len("decoder.y_embedder.decoder.") :]
                    )
                new_sd[nk] = v

        model.load_state_dict(new_sd, strict=True)
        if fold_adaln and not model.config.folded:
            model.fold_adaln()
        return model.to(torch_dtype)
