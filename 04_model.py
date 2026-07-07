"""
04_model.py
ConvLSTM encoder + U-Net decoder for spatiotemporal rainfall prediction.

Architecture:
  Input  : (B, T, C, H, W)    — T=18 frames, C=3 channels, H=W=256
  Encoder: 3-layer ConvLSTM   — extracts spatiotemporal features
  Decoder: 3-level U-Net      — upsamples with skip connections to pixel grid
  Output : (B, 1, H, W)       — rainfall rate (mm/hr) at T + FORECAST_STEPS
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import IN_CHANNELS, HIDDEN_DIMS, KERNEL_SIZE, SEQUENCE_LEN

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt


# ── ConvLSTM cell ─────────────────────────────────────────────────────────────

class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch, hidden_ch, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.hidden_ch = hidden_ch
        self.conv = nn.Conv2d(in_ch + hidden_ch, 4 * hidden_ch,
                              kernel_size=kernel_size, padding=pad, bias=True)

    def forward(self, x, h, c):
        i, f, g, o = self.conv(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        i = torch.sigmoid(i);  f = torch.sigmoid(f)
        g = torch.tanh(g);     o = torch.sigmoid(o)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, B, H, W, device):
        return (torch.zeros(B, self.hidden_ch, H, W, device=device),
                torch.zeros(B, self.hidden_ch, H, W, device=device))


# ── multi-layer ConvLSTM encoder ──────────────────────────────────────────────

class ConvLSTMEncoder(nn.Module):
    """
    Processes a (B, T, C, H, W) sequence through stacked ConvLSTM layers.
    Returns the final hidden state of EACH layer (used as skip connections).

    Gradient checkpointing (enabled during training) avoids storing all T
    timesteps of intermediate activations, keeping VRAM use proportional to
    the model size rather than T × model size.
    """
    def __init__(self, in_ch, hidden_dims, kernel_size=3):
        super().__init__()
        dims = [in_ch] + list(hidden_dims)
        self.cells = nn.ModuleList([
            ConvLSTMCell(dims[i], dims[i+1], kernel_size)
            for i in range(len(dims) - 1)
        ])

    def _step(self, t_inp, *flat_states):
        """One timestep across all stacked cells. Signature suits grad checkpoint."""
        n = len(self.cells)
        states = [(flat_states[2*k], flat_states[2*k+1]) for k in range(n)]
        new_h, new_c = [], []
        x = t_inp
        for i, cell in enumerate(self.cells):
            h, c = cell(x, states[i][0], states[i][1])
            new_h.append(h); new_c.append(c)
            x = h
        return tuple(v for pair in zip(new_h, new_c) for v in pair)

    def forward(self, x):
        B, T, C, H, W = x.shape
        device = x.device
        states = [cell.init_hidden(B, H, W, device) for cell in self.cells]

        for t in range(T):
            flat = tuple(v for h, c in states for v in (h, c))
            if self.training:
                out = _grad_ckpt(self._step, x[:, t], *flat, use_reentrant=False)
            else:
                out = self._step(x[:, t], *flat)
            n = len(self.cells)
            states = [(out[2*k], out[2*k+1]) for k in range(n)]

        return [states[k][0] for k in range(len(self.cells))]


# ── U-Net decoder block ───────────────────────────────────────────────────────

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ── full model ────────────────────────────────────────────────────────────────

class ConvLSTMUNet(nn.Module):
    """
    ConvLSTM encoder + U-Net decoder.

    hidden_dims controls the depth of both encoder and decoder.
    E.g. hidden_dims=[64, 128, 256]:
      - Encoder: 3 ConvLSTM layers with 64 / 128 / 256 feature maps
      - Decoder: 3 up-stages 256→128 / 128→64 / 64→32 with skip connections
      - Head   : 1×1 conv → 1 output channel (rainfall)
    """
    def __init__(self, in_ch=IN_CHANNELS, hidden_dims=None, kernel_size=KERNEL_SIZE):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = HIDDEN_DIMS

        self.encoder = ConvLSTMEncoder(in_ch, hidden_dims, kernel_size)

        # decoder: reverse hidden_dims
        rev = list(reversed(hidden_dims))
        self.dec_blocks = nn.ModuleList()
        for i in range(len(rev) - 1):
            self.dec_blocks.append(DecoderBlock(rev[i], rev[i+1], rev[i+1]))

        self.head = nn.Sequential(
            nn.Conv2d(rev[-1], 32, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Softplus(),   # ensures non-negative rainfall output
        )

    def forward(self, x):
        hs = self.encoder(x)   # [h_deep, ..., h_shallow]  (deepest first in rev order)

        feat = hs[-1]          # deepest ConvLSTM hidden state = bottleneck
        skips = list(reversed(hs[:-1]))   # skip connections from shallower layers

        for block, skip in zip(self.dec_blocks, skips):
            feat = block(feat, skip)

        return self.head(feat)   # (B, 1, H, W)


# ── optional ViViT stub ───────────────────────────────────────────────────────
# Replace ConvLSTMUNet with this once sufficient training data exists.

class ViViTRainfallStub(nn.Module):
    """
    Placeholder for a Video Vision Transformer (ViViT) encoder.
    Requires timm ≥ 0.9 with video_transformer support.

    Install:  pip install timm
    Swap in:  set MODEL_TYPE = "vivit" in config.py
    """
    def __init__(self, in_ch=IN_CHANNELS, seq_len=SEQUENCE_LEN,
                 patch_spatial=16, patch_temporal=2, embed_dim=768, depth=12):
        super().__init__()
        raise NotImplementedError(
            "ViViT stub — install timm and implement tubelet embedding + "
            "spatial-temporal attention blocks before using."
        )

    def forward(self, x):
        pass


# ── factory ───────────────────────────────────────────────────────────────────

def build_model(model_type=None):
    from config import MODEL_TYPE
    kind = model_type or MODEL_TYPE
    if kind == "convlstm":
        return ConvLSTMUNet()
    elif kind == "vivit":
        return ViViTRainfallStub()
    raise ValueError(f"Unknown MODEL_TYPE: {kind}")


if __name__ == "__main__":
    model = ConvLSTMUNet()
    total = sum(p.numel() for p in model.parameters())
    print(f"ConvLSTMUNet  params: {total:,}")

    B, T, C, H, W = 2, SEQUENCE_LEN, IN_CHANNELS, 256, 256
    dummy = torch.zeros(B, T, C, H, W)
    with torch.no_grad():
        out = model(dummy)
    print(f"Input : {tuple(dummy.shape)}")
    print(f"Output: {tuple(out.shape)}")   # (2, 1, 256, 256)
