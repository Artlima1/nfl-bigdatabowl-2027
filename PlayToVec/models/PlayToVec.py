"""PlayToVec: encode a player's movement on one play into a fixed-size embedding.

Encoders: TCNEncoder (default) and GRUEncoder, selected by name through ENCODERS.

Input is the kinematic tensor written by PlayToVec/preprocess.py:
    X    (B, T, C) float32, t = 0 at the snap, 10 Hz, zero-padded
    mask (B, T)    bool, True where a frame exists
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class GRUEncoder(nn.Module):
    """GRU over a masked movement track -> one embedding per track.

    Each valid frame is projected to `hidden_dim`, then a (optionally bidirectional)
    GRU runs over the track up to its last valid frame (packed, so trailing padding
    is never seen). The final hidden state of the top layer (both directions
    concatenated if bidirectional) is projected to `embed_dim`.

    The mask is also fed as an input channel, so the GRU can tell an interior
    missing frame (hole left by `align_frames`) from a real zero reading.
    """

    def __init__(
        self,
        in_channels: int = 9,
        hidden_dim: int = 128,
        embed_dim: int = 64,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels + 1, hidden_dim),  # +1 for the mask channel
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        n_dirs = 2 if bidirectional else 1
        self.head = nn.Sequential(
            nn.LayerNorm(n_dirs * hidden_dim),
            nn.Linear(n_dirs * hidden_dim, embed_dim),
        )
        self.n_dirs = n_dirs
        self.embed_dim = embed_dim

    @staticmethod
    def lengths_from_mask(mask: torch.Tensor) -> torch.Tensor:
        """Length = index of the last valid frame + 1 (at least 1, so empty tracks don't break packing)."""
        T = mask.shape[1]
        idx = torch.arange(1, T + 1, device=mask.device).expand_as(mask)
        return (idx * mask).amax(dim=1).clamp(min=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C), mask: (B, T) bool -> (B, embed_dim)."""
        m = mask.unsqueeze(-1).to(x.dtype)
        h = self.input_proj(torch.cat([x * m, m], dim=-1))

        lengths = self.lengths_from_mask(mask).cpu()
        packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)  # (num_layers * n_dirs, B, hidden_dim)

        last = h_n[-self.n_dirs:]  # top layer, all directions
        last = last.transpose(0, 1).reshape(x.shape[0], -1)  # (B, n_dirs * hidden_dim)
        return self.head(last)


class _TemporalBlock(nn.Module):
    """Residual block: two dilated non-causal 1D convs (same length), LayerNorm over channels, GELU, dropout."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size - 1) // 2 * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def _norm(self, norm: nn.LayerNorm, h: torch.Tensor) -> torch.Tensor:
        return norm(h.transpose(1, 2)).transpose(1, 2)  # (B, C, T): normalize each frame over channels

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """h: (B, C, T), m: (B, 1, T) float mask. Padded frames are re-zeroed so they never leak into valid ones."""
        y = self.drop(self.act(self._norm(self.norm1, self.conv1(h)))) * m
        y = self.drop(self.act(self._norm(self.norm2, self.conv2(y)))) * m
        return (h + y) * m


class TCNEncoder(nn.Module):
    """1D temporal CNN over a masked movement track -> one embedding per track.

    Each frame ([x * mask, mask], as in GRUEncoder) is projected to `hidden_dim` by a 1x1 conv,
    then passed through `n_blocks` residual blocks with dilations 1, 2, 4, ... The convs are
    non-causal: the whole track is known when encoding, so each frame sees both past and future.
    Receptive field = 1 + 2 * (kernel_size - 1) * (2**n_blocks - 1) frames; the default
    (k=3, 4 blocks) gives 61 frames, which covers the full 50-frame (5 s) track.

    Frame features are pooled over valid frames only (masked mean and masked max,
    concatenated) and projected to `embed_dim`. Mean pooling summarises the whole route;
    max pooling keeps short events (the burst off the line, the break).
    """

    def __init__(
        self,
        in_channels: int = 9,
        hidden_dim: int = 128,
        embed_dim: int = 64,
        n_blocks: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd to keep the sequence length"
        self.input_proj = nn.Conv1d(in_channels + 1, hidden_dim, kernel_size=1)  # +1 for the mask channel
        self.blocks = nn.ModuleList(
            [_TemporalBlock(hidden_dim, kernel_size, 2 ** i, dropout) for i in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, embed_dim),
        )
        self.embed_dim = embed_dim
        self.receptive_field = 1 + 2 * (kernel_size - 1) * (2 ** n_blocks - 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C), mask: (B, T) bool -> (B, embed_dim)."""
        m = mask.unsqueeze(1).to(x.dtype)                        # (B, 1, T)
        h = torch.cat([x.transpose(1, 2) * m, m], dim=1)         # (B, C + 1, T)
        h = self.input_proj(h) * m
        for block in self.blocks:
            h = block(h, m)

        n_valid = m.sum(-1).clamp(min=1)                         # (B, 1)
        mean = h.sum(-1) / n_valid
        mx = h.masked_fill(m == 0, float("-inf")).amax(-1)
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))  # empty tracks -> 0
        return self.head(torch.cat([mean, mx], dim=-1))


ENCODERS = {"gru": GRUEncoder, "tcn": TCNEncoder}


class MLPFrameDecoder(nn.Module):
    """Small MLP that reconstructs a frame from the track embedding and the frame's time index.

    For each queried frame t, the input is [z, time_emb(t)] and the output is the
    `out_channels` values at that frame. Because the decoder sees only z and t (no
    neighbouring frames), everything about the track has to pass through z, which
    is what pushes the encoder to put the movement into the embedding.

    Training use: hide some valid frames from the encoder (set them False in its
    mask), encode, then ask the decoder for exactly those hidden frames.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        out_channels: int = 9,
        max_len: int = 50,
        time_dim: int = 16,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.time_emb = nn.Embedding(max_len, time_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim + time_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_channels),
        )
        self.max_len = max_len

    def forward(self, z: torch.Tensor, t_idx: torch.Tensor | None = None) -> torch.Tensor:
        """z: (B, E); t_idx: (B, K) long frame indices, or None for all frames -> (B, K, C)."""
        B = z.shape[0]
        if t_idx is None:
            t_idx = torch.arange(self.max_len, device=z.device).expand(B, -1)
        K = t_idx.shape[1]
        h = torch.cat([z.unsqueeze(1).expand(B, K, -1), self.time_emb(t_idx)], dim=-1)
        return self.mlp(h)


def masked_recon_step(enc, dec, x, mask, hidden) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked-frame objective: encode visible frames, decode all frames, score the hidden ones.

    Returns (loss, per-frame squared error (B, T, C)). Lives here, not in train.py,
    so both train.py and eval.py can use it without importing each other.
    """
    z = enc(x, mask & ~hidden)
    pred = dec(z)  # (B, T, C)
    sq_err = (pred - x) ** 2
    w = hidden.unsqueeze(-1).to(x.dtype)
    loss = (sq_err * w).sum() / (w.sum() * x.shape[-1]).clamp(min=1)
    return loss, sq_err
