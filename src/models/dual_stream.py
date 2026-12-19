import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from src.models.layers import (
    TimeEmbeddings,
    TransformerTextAdapter,
    MultimodalRopeEmbedder,
    MixedPrecisionRMSNorm,
    _default_rope_axes_dims,
)


def _apply_multimodal_rope(
    x: torch.Tensor,
    freqs: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    if freqs is None:
        return x
    cos, sin = freqs
    sh = x.shape

    # Real-valued elementwise math (fuses cleanly in TorchInductor)
    x_pair = x.view(*sh[:-1], -1, 2)
    x0 = x_pair[..., 0]
    x1 = x_pair[..., 1]

    # pre unsqueeze in forward
    if cos.ndim == 3:
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
    if cos.dtype != x.dtype:
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)

    out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
    return out.reshape(sh)


class SwiGLUFFN(nn.Module):
    def __init__(self, hidden_size: int, hidden_features: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(hidden_size, 2 * hidden_features)
        self.w3 = nn.Linear(hidden_features, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class MMDiTAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        eps: float = 1e-5,
        update_text: bool = True,
        use_gated_attn: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.update_text = update_text
        self.use_gated_attn = use_gated_attn

        self.qkv_image = nn.Linear(hidden_size, 3 * hidden_size)
        self.qkv_text = nn.Linear(hidden_size, 3 * hidden_size)

        self.q_norm = MixedPrecisionRMSNorm(self.head_dim, eps=eps)
        self.k_norm = MixedPrecisionRMSNorm(self.head_dim, eps=eps)

        self.proj_image = nn.Linear(hidden_size, hidden_size)
        self.proj_text = nn.Linear(hidden_size, hidden_size)
        if self.use_gated_attn:
            self.gate_image = nn.Linear(hidden_size, hidden_size)
            if self.update_text:
                self.gate_text = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        image_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        image_freqs: tuple[torch.Tensor, torch.Tensor],
        text_freqs: tuple[torch.Tensor, torch.Tensor],
        text_mask: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        text_mask_scale: torch.Tensor | None = None,
        joint_freqs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, image_len, _ = image_tokens.shape
        text_len = text_tokens.shape[1]

        def project(linear: nn.Linear, x: torch.Tensor):
            qkv = linear(x).reshape(bsz, x.shape[1], 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            return q, k, v

        q_image, k_image, v_image = project(self.qkv_image, image_tokens)
        q_text, k_text, v_text = project(self.qkv_text, text_tokens)

        # Concat before QK-norm and RoPE to halve kernel launches
        q = self.q_norm(torch.cat([q_image, q_text], dim=1))
        k = self.k_norm(torch.cat([k_image, k_text], dim=1))
        v = torch.cat([v_image, v_text], dim=1)

        if joint_freqs is None and image_freqs is not None and text_freqs is not None:
            joint_freqs = (
                torch.cat([image_freqs[0], text_freqs[0]], dim=1),
                torch.cat([image_freqs[1], text_freqs[1]], dim=1),
            )
        if joint_freqs is not None:
            q = _apply_multimodal_rope(q, joint_freqs)
            k = _apply_multimodal_rope(k, joint_freqs)

        # Contiguous [B, Heads, SeqLen, HeadDim] layout for attention kernels
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if attn_mask is None and text_mask is not None:
            image_mask = torch.ones(
                (bsz, image_len), dtype=torch.bool, device=text_tokens.device
            )
            key_mask = torch.cat([image_mask, text_mask.bool()], dim=1)
            attn_mask = key_mask[:, None, None, :]

        # uses xformers instead of fa2 if mask is passed
        # TODO: test flex attention
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        out = out.transpose(1, 2).reshape(bsz, image_len + text_len, self.hidden_size)

        attn_img = out[:, :image_len]
        if self.use_gated_attn:
            attn_img = attn_img * torch.sigmoid(self.gate_image(image_tokens))
        out_img = self.proj_image(attn_img)
        if not self.update_text:
            return out_img, None

        out_txt = out[:, image_len:]
        if self.use_gated_attn:
            out_txt = out_txt * torch.sigmoid(self.gate_text(text_tokens))
        if text_mask_scale is None and text_mask is not None:
            text_mask_scale = text_mask[:, :, None].to(out.dtype)
        if text_mask_scale is not None:
            out_txt = out_txt * text_mask_scale
        return out_img, self.proj_text(out_txt)


class DualStreamDiTBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        eps: float = 1e-5,
        use_skip: bool = False,
        use_checkpointing: bool = True,
        update_text: bool = True,
        use_gated_attn: bool = False,
    ) -> None:
        super().__init__()
        self.use_skip = use_skip
        self.use_checkpointing = use_checkpointing
        self.update_text = update_text
        if use_skip:
            self.skip_linear_image = nn.Linear(2 * hidden_size, hidden_size)
            self.skip_linear_text = nn.Linear(2 * hidden_size, hidden_size)

        # Sandwich Norm
        self.norm1 = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        self.norm2 = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        self.norm3 = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        self.norm4 = MixedPrecisionRMSNorm(hidden_size, eps=eps)

        self.attn = MMDiTAttention(
            hidden_size,
            num_heads,
            eps=eps,
            update_text=update_text,
            use_gated_attn=use_gated_attn,
        )

        hidden_features = int(2 / 3 * int(hidden_size * mlp_ratio))
        # Round up to next multiple of 128
        if hidden_features % 128 != 0:
            hidden_features = ((hidden_features + 127) // 128) * 128

        self.mlp_image = SwiGLUFFN(hidden_size, hidden_features)
        self.mlp_text = SwiGLUFFN(hidden_size, hidden_features)

    def _checkpoint(self, module, *args, **kwargs):
        if self.use_checkpointing:
            return torch.utils.checkpoint.checkpoint(
                module, *args, **kwargs, use_reentrant=False
            )
        else:
            return module(*args, **kwargs)

    def _run_skip(
        self,
        image_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        skip_image: torch.Tensor,
        skip_text: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encapsulates skip connection calculations to checkpoint them."""
        img_out = self.skip_linear_image(torch.cat([image_tokens, skip_image], dim=-1))
        if not self.update_text:
            return img_out, text_tokens
        txt_out = self.skip_linear_text(torch.cat([text_tokens, skip_text], dim=-1))
        return img_out, txt_out

    def _run_post_attn(
        self,
        image_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        image_attn: torch.Tensor,
        text_attn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Groups all post-attention calculations to discard intermediates."""
        image_tokens = image_tokens + self.norm3(image_attn)

        # inner sandwich norms (norm2 -> FFN -> norm4)
        image_mlp = self.norm4(self.mlp_image(self.norm2(image_tokens)))
        image_tokens = image_tokens + image_mlp

        if self.update_text and text_attn is not None:
            text_tokens = text_tokens + self.norm3(text_attn)
            text_mlp = self.norm4(self.mlp_text(self.norm2(text_tokens)))
            text_tokens = text_tokens + text_mlp

        # use token mask out of checkpoint as no grad tensors ignored
        return image_tokens, text_tokens

    def forward(
        self,
        image_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        image_freqs: tuple[torch.Tensor, torch.Tensor],
        text_freqs: tuple[torch.Tensor, torch.Tensor],
        text_mask: torch.Tensor,
        skip: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
        text_mask_scale: Optional[torch.Tensor] = None,
        joint_freqs: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if text_mask is not None:
            if attn_mask is None:
                bsz, img_len = image_tokens.shape[0], image_tokens.shape[1]
                img_mask = torch.ones(
                    (bsz, img_len),
                    dtype=torch.bool,
                    device=text_tokens.device,
                )
                key_mask = torch.cat([img_mask, text_mask.bool()], dim=1)
                attn_mask = key_mask[:, None, None, :]
            if text_mask_scale is None:
                text_mask_scale = text_mask[:, :, None].to(text_tokens.dtype)

        if self.use_skip and skip is not None:
            image_tokens, text_tokens = self._checkpoint(
                self._run_skip,
                image_tokens,
                text_tokens,
                skip[0],
                skip[1],
            )

        image_attn, text_attn = self.attn(
            self.norm1(image_tokens),
            self.norm1(text_tokens),
            image_freqs,
            text_freqs,
            text_mask,
            attn_mask=attn_mask,
            text_mask_scale=text_mask_scale,
            joint_freqs=joint_freqs,
        )

        image_tokens, text_tokens = self._checkpoint(
            self._run_post_attn,
            image_tokens,
            text_tokens,
            image_attn,
            text_attn,
        )

        if self.update_text and text_mask_scale is not None:
            text_tokens = text_tokens * text_mask_scale
        return image_tokens, text_tokens


# from https://github.com/NJU-PCALab/DiP/blob/main/src/models/transformer/dip.py#L212
class LocalDecoder(nn.Module):
    """
    Lightweight 4-stage convolutional U-Net patch detailer head (DiP).
    Restores high-frequency textures per patch conditioned on backbone tokens.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        cond_hidden_size: int = 768,
        upsample_mode: str = "nearest_conv",
        use_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upsample_mode = upsample_mode
        self.use_checkpointing = use_checkpointing

        # Encoder: 16x16 -> 8x8 -> 4x4 -> 2x2 -> 1x1
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pool1 = nn.MaxPool2d(2, stride=2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pool2 = nn.MaxPool2d(2, stride=2)

        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pool3 = nn.MaxPool2d(2, stride=2)

        self.enc4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pool4 = nn.MaxPool2d(2, stride=2)

        # Bottleneck: Injects global token feature vector s_i
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512 + cond_hidden_size, 512, kernel_size=1),
            nn.SiLU(),
        )

        # Decoder: 1x1 -> 2x2 -> 4x4 -> 8x8 -> 16x16
        if self.upsample_mode == "nearest_conv":
            self.up4 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
            )
            self.up3 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
            )
            self.up2 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
            )
            self.up1 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
            )
        else:
            self.up4 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
            self.up3 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
            self.up2 = nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2)
            self.up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)

        self.dec4 = nn.Sequential(
            nn.Conv2d(512 + 512, 256, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.dec3 = nn.Sequential(
            nn.Conv2d(256 + 256, 128, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(128 + 128, 64, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1),
            nn.SiLU(),
        )

        self.out_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """
        Initializes U-Net with Kaiming Normal for SiLU activations.
        Under x0-pred, out_conv uses Xavier Uniform to avoid -x_t/(1-t) spikes;
        under v-pred, out_conv is zeroed out to start with zero velocity.
        """
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                if m is self.out_conv:
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                else:
                    nn.init.kaiming_normal_(
                        m.weight, mode="fan_in", nonlinearity="relu"
                    )
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Raw noisy pixel patch tensor of shape [B * N, C, 16, 16].
            c: DiT conditioning token tensor of shape [B * N, D, 1, 1].
        """

        def _forward_impl(x_in, c_in):
            enc1_out = self.enc1(x_in)
            p1 = self.pool1(enc1_out)

            enc2_out = self.enc2(p1)
            p2 = self.pool2(enc2_out)

            enc3_out = self.enc3(p2)
            p3 = self.pool3(enc3_out)

            enc4_out = self.enc4(p3)
            p4 = self.pool4(enc4_out)

            if c_in.shape[-2:] != p4.shape[-2:]:
                c_in = F.interpolate(c_in, size=p4.shape[-2:], mode="nearest")

            bottleneck_in = torch.cat([p4, c_in], dim=1)
            b_out = self.bottleneck(bottleneck_in)

            d4 = self.up4(b_out)
            d4 = self.dec4(torch.cat([d4, enc4_out], dim=1))

            d3 = self.up3(d4)
            d3 = self.dec3(torch.cat([d3, enc3_out], dim=1))

            d2 = self.up2(d3)
            d2 = self.dec2(torch.cat([d2, enc2_out], dim=1))

            d1 = self.up1(d2)
            d1 = self.dec1(torch.cat([d1, enc1_out], dim=1))

            return self.out_conv(d1)

        if self.use_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward_impl, x, c, use_reentrant=False
            )
        return _forward_impl(x, c)


class DualStreamDiT(nn.Module):
    """
    Lightweight Dual-Stream DiT based on the i1 paper.
    Uses Time Token prepending instead of AdaLN to support Flow Matching efficiently.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        patch_size: int = 2,
        hidden_size: int = 768,
        depth: int = 16,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        text_embed_dim: int = 768,
        use_checkpointing: bool = True,
        eps: float = 1e-5,
        use_rope_text_adapter: bool = False,
        norm_type: str = "layer_norm",
        activation_func: str = "geglu",
        skip_checkpointing_layers: int = 0,
        use_pixel_decoder: bool = False,
        input_level: str = "patch_level",
        upsample_mode: str = "ConvTranspose",
        use_gated_attn: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.use_checkpointing = use_checkpointing
        self.skip_checkpointing_layers = skip_checkpointing_layers
        # in the original i1 paper the don't use it
        self.use_rope_text_adapter = use_rope_text_adapter
        self.use_pixel_decoder = use_pixel_decoder
        self.input_level = input_level
        self.use_gated_attn = bool(use_gated_attn)

        def should_checkpoint(layer_idx: int) -> bool:
            return self.use_checkpointing and (
                layer_idx >= self.skip_checkpointing_layers
            )

        current_layer_idx = 0

        # 1. Image Embedder
        self.x_embedder = nn.Conv2d(
            in_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        self._initialize_patch_embed()

        # 2. Time Embedder (Used as a prepended token)
        self.time_embedding = TimeEmbeddings(sinusoidal_dim=256, output_dim=hidden_size)
        self.time_token_proj = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )

        # 3. Transformer Text Adapter
        text_adapter_layers = 2
        self.text_adapter = TransformerTextAdapter(
            in_channels=text_embed_dim,
            hidden_size=hidden_size,
            num_layers=text_adapter_layers,
            num_attention_heads=num_heads,
            ffn_expansion_ratio=mlp_ratio,
            use_checkpointing=should_checkpoint(current_layer_idx),
            norm_type=norm_type,
            activation_func=activation_func,
        )
        current_layer_idx += text_adapter_layers

        # 4. 3D RoPE
        head_dim = hidden_size // num_heads
        axes_dims = _default_rope_axes_dims(head_dim)
        self.rope_embedder = MultimodalRopeEmbedder(
            axes_dims,
        )

        # 5. Dual Stream Blocks (with Long Skip Connections)
        num_in_blocks = depth // 2
        in_start_idx = current_layer_idx
        self.in_blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio,
                    eps=eps,
                    use_checkpointing=should_checkpoint(in_start_idx + i),
                    use_gated_attn=self.use_gated_attn,
                )
                for i in range(num_in_blocks)
            ]
        )
        current_layer_idx += num_in_blocks

        self.mid_block = DualStreamDiTBlock(
            hidden_size,
            num_heads,
            mlp_ratio,
            eps=eps,
            use_checkpointing=should_checkpoint(current_layer_idx),
            use_gated_attn=self.use_gated_attn,
        )
        current_layer_idx += 1

        out_start_idx = current_layer_idx
        self.out_blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio,
                    eps=eps,
                    use_skip=True,
                    update_text=(i < num_in_blocks),
                    use_checkpointing=should_checkpoint(out_start_idx + i),
                    use_gated_attn=self.use_gated_attn,
                )
                for i in range(1, num_in_blocks + 1)
            ]
        )
        current_layer_idx += num_in_blocks

        self.norm_final = MixedPrecisionRMSNorm(hidden_size, eps=eps)

        if self.use_pixel_decoder:
            self.pixel_decoder = LocalDecoder(
                in_channels=in_channels,
                out_channels=out_channels,
                cond_hidden_size=hidden_size,
                upsample_mode=upsample_mode,
                use_checkpointing=self.use_checkpointing,
            )
            self.proj_out = None
        else:
            self.pixel_decoder = None
            self.proj_out = nn.Linear(
                hidden_size, patch_size * patch_size * out_channels
            )
            self._zero_initialize_output()

        # Freeze dead text path in the final decoder block (output is discarded)
        if len(self.out_blocks) > 0:
            last_block = self.out_blocks[-1]
            for p in last_block.attn.proj_text.parameters():
                p.requires_grad = False
            for p in last_block.mlp_text.parameters():
                p.requires_grad = False
            if last_block.use_skip:
                for p in last_block.skip_linear_text.parameters():
                    p.requires_grad = False

    def _initialize_patch_embed(self) -> None:
        """Initialize patch embedding like nn.Linear (standard DiT practice)."""
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        if self.x_embedder.bias is not None:
            nn.init.zeros_(self.x_embedder.bias)

    def _zero_initialize_output(self):
        """Crucial for diffusion/flow matching: start by predicting zero velocity/noise."""
        if self.proj_out is not None:
            nn.init.zeros_(self.proj_out.weight)
            nn.init.zeros_(self.proj_out.bias)

    def _build_position_ids(
        self,
        text_mask: torch.Tensor,
        h: int,
        w: int,
        pos_map: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, text_len = text_mask.shape
        device = text_mask.device

        caption_positions = torch.arange(text_len, dtype=torch.long, device=device)[
            None
        ].expand(bsz, text_len)
        caption_positions = torch.where(
            text_mask.bool(),
            caption_positions,
            torch.zeros_like(caption_positions),
        )
        zeros = torch.zeros_like(caption_positions)
        caption_ids = torch.stack((caption_positions, zeros, zeros), dim=-1)

        num_image_tokens = h * w
        text_lengths = text_mask.sum(dim=1, dtype=torch.float32)
        image_time = text_lengths[:, None].expand(bsz, num_image_tokens)

        if pos_map is not None:
            if pos_map.ndim == 4:
                pos_map = pos_map.flatten(1, 2)
            if pos_map.ndim == 2:
                pos_map = pos_map.unsqueeze(0).expand(bsz, -1, -1)
            pos_map = pos_map.to(device, dtype=torch.float32)
            row_coords = pos_map[..., 0]
            col_coords = pos_map[..., 1]
        else:
            # Vectorized meshgrid construction without repeat_interleave
            grid_y, grid_x = torch.meshgrid(
                torch.arange(h, device=device, dtype=torch.float32),
                torch.arange(w, device=device, dtype=torch.float32),
                indexing="ij",
            )
            row_coords = grid_y.reshape(-1)[None].expand(bsz, num_image_tokens)
            col_coords = grid_x.reshape(-1)[None].expand(bsz, num_image_tokens)

        image_ids = torch.stack((image_time, row_coords, col_coords), dim=-1)

        return caption_ids, image_ids

    def get_params(
        self,
    ) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _decode_output(
        self,
        image_tokens: torch.Tensor,
        x: torch.Tensor,
        bsz: int,
        h_patches: int,
        w_patches: int,
        p: int,
        H: int,
        W: int,
    ) -> torch.Tensor:
        """Synthesizes final prediction via LocalDecoder or linear projection."""
        s = self.norm_final(image_tokens)

        if self.pixel_decoder is not None:
            if self.input_level == "patch_level":
                num_patches = h_patches * w_patches
                k = self.patch_size // 16
                s_cond = s.reshape(bsz * num_patches, self.hidden_size, 1, 1)
                if k > 1:
                    s_cond = s_cond.expand(-1, -1, k, k)

                # Extract patches: [B, C, H, W] -> [B * N, C, P, P]
                x_patches = (
                    x.view(bsz, self.in_channels, h_patches, p, w_patches, p)
                    .permute(0, 2, 4, 1, 3, 5)
                    .reshape(bsz * num_patches, self.in_channels, p, p)
                )
                # Extract patches: [B, C, H, W] -> [B * N, C, P, P]
                chunk_size = 8192
                total_patches = bsz * num_patches
                if total_patches > chunk_size:
                    out_list = []
                    for idx in range(0, total_patches, chunk_size):
                        end_idx = min(idx + chunk_size, total_patches)
                        chunk_out = self.pixel_decoder(
                            x_patches[idx:end_idx],
                            s_cond[idx:end_idx],
                        )
                        out_list.append(chunk_out)
                    out_patches = torch.cat(out_list, dim=0)
                else:
                    out_patches = self.pixel_decoder(x_patches, s_cond)

                # Fold patches back into full image: [B * N, C, P, P] -> [B, C, H, W]
                tokens = (
                    out_patches.view(bsz, h_patches, w_patches, self.out_channels, p, p)
                    .permute(0, 3, 1, 4, 2, 5)
                    .reshape(bsz, self.out_channels, H, W)
                )
                return tokens
            elif self.input_level == "image_level":
                s_cond = s.view(bsz, h_patches, w_patches, self.hidden_size)
                s_cond = s_cond.permute(0, 3, 1, 2).contiguous()
                return self.pixel_decoder(x, s_cond)

        # norm already applied before
        tokens = self.proj_out(s)  # [B, H*W, p*p*C_out]
        tokens = tokens.reshape(bsz, h_patches, w_patches, p, p, self.out_channels)
        tokens = tokens.permute(0, 5, 1, 3, 2, 4).reshape(bsz, self.out_channels, H, W)
        return tokens

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        pos_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, _, H, W = x.shape
        p = self.patch_size
        h_patches, w_patches = H // p, W // p

        # 1. Patchify Image
        image_tokens = self.x_embedder(x).flatten(2).transpose(1, 2)  # [B, H*W, C]

        # 2. Prepare Time Token
        t_emb = self.time_embedding(t, x)
        time_token = self.time_token_proj(t_emb).unsqueeze(1)  # [B, 1, C]

        time_mask = torch.ones((bsz, 1), dtype=torch.bool, device=x.device)
        text_mask = torch.cat([time_mask, attention_mask.bool()], dim=1)

        # 3D RoPE Frequencies
        text_pos_ids, image_pos_ids = self._build_position_ids(
            text_mask, h_patches, w_patches, pos_map=pos_map
        )
        seq_img = image_tokens.shape[1]
        all_pos_ids = torch.cat([image_pos_ids, text_pos_ids], dim=1)
        cos, sin = self.rope_embedder(all_pos_ids)

        text_rotary_emb = None
        # not used in orig i1 paper
        if self.use_rope_text_adapter:
            text_len = encoder_hidden_states.shape[1]
            # Expand cos and sin to full HeadDim for apply_rotary_emb
            cos_full = torch.cat([cos, cos], dim=-1)
            sin_full = torch.cat([sin, sin], dim=-1)
            rotary_emb = torch.cat([cos_full, sin_full], dim=-1)
            # first token is time step
            text_rotary_emb = rotary_emb[:, seq_img + 1 : seq_img + 1 + text_len]

        # 3. Prepare Text Tokens
        text_tokens = self.text_adapter(
            encoder_hidden_states,
            attention_mask=attention_mask,
            text_rotary_emb=text_rotary_emb,
        )
        text_tokens = torch.cat([time_token, text_tokens], dim=1)

        # Cast/unsqueeze RoPE tables and build masks once for all blocks
        act_dtype = image_tokens.dtype
        cos = cos.to(act_dtype).unsqueeze(2)
        sin = sin.to(act_dtype).unsqueeze(2)

        joint_freqs = (cos, sin)
        image_freqs = (cos[:, :seq_img], sin[:, :seq_img])
        text_freqs = (cos[:, seq_img:], sin[:, seq_img:])

        image_mask = torch.ones((bsz, seq_img), dtype=torch.bool, device=x.device)
        attn_mask = torch.cat([image_mask, text_mask], dim=1)[:, None, None, :]
        # text attention mask on activation dtype
        text_mask_scale = text_mask[:, :, None].to(act_dtype)

        skips = []
        for block in self.in_blocks:
            image_tokens, text_tokens = block(
                image_tokens,
                text_tokens,
                image_freqs,
                text_freqs,
                text_mask,
                attn_mask=attn_mask,
                text_mask_scale=text_mask_scale,
                joint_freqs=joint_freqs,
            )
            skips.append((image_tokens, text_tokens))

        image_tokens, text_tokens = self.mid_block(
            image_tokens,
            text_tokens,
            image_freqs,
            text_freqs,
            text_mask,
            attn_mask=attn_mask,
            text_mask_scale=text_mask_scale,
            joint_freqs=joint_freqs,
        )

        for block in self.out_blocks:
            skip_tensors = skips.pop()
            image_tokens, text_tokens = block(
                image_tokens,
                text_tokens,
                image_freqs,
                text_freqs,
                text_mask,
                skip=skip_tensors,
                attn_mask=attn_mask,
                text_mask_scale=text_mask_scale,
                joint_freqs=joint_freqs,
            )

        return self._decode_output(image_tokens, x, bsz, h_patches, w_patches, p, H, W)
