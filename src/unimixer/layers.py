"""Row-vector DAHM, sequence lookup and normalized per-token feed-forward layers."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def unit(x: Tensor) -> Tensor:
    return F.normalize(x, dim=-1, eps=1e-6)


def ball(x: Tensor, dim: int = -1) -> Tensor:
    """Project onto the closed unit ball. For matrix columns pass dim=-2."""
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1.0)


def attention(q: Tensor, k: Tensor, valid: Tensor) -> Tensor:
    """Masked [batch, query, event] probabilities with exact zero on empty histories."""
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    mask = valid.unsqueeze(1)
    scores = scores.masked_fill(~mask, -torch.inf)
    scores = torch.where(mask.any(-1, keepdim=True), scores, 0.0)
    return scores.softmax(-1).masked_fill(~mask, 0.0)


def joint_scale(weight: Tensor, attn: Tensor) -> Tensor:
    """Eq. 18 / Appendix A. Output shape [batch, target token, channel]."""
    feature_sq = weight.square().sum(dim=1).T  # [D, source, target] -> [target, D]
    event_sq = attn.square().sum(dim=-1, keepdim=True)
    return (feature_sq + event_sq).clamp_min(1.0).sqrt()


def matrices(count: int, inp: int, out: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(count, inp, out) / math.sqrt(inp))


class Basis(nn.Module):
    """One learned linear combination per token (local) or channel (global)."""

    def __init__(self, count: int, size: int, bases: int):
        super().__init__()
        self.bank = matrices(bases, size, size)
        self.coefficients = nn.Parameter(torch.randn(count, bases) / math.sqrt(bases))

    def forward(self) -> Tensor:
        return torch.einsum("ck,kij->cij", self.coefficients, self.bank)


class TokenFFN(nn.Module):
    """Equations 11–12. A single expert shares dimension scales across tokens."""

    def __init__(self, tokens: int, width: int, experts: int):
        super().__init__()
        hidden = width * 2
        self.experts = experts
        self.up_gate = nn.Parameter(
            matrices(tokens * experts, width, 2 * hidden).view(
                tokens, experts, width, 2 * hidden
            )
        )
        self.down = nn.Parameter(
            matrices(tokens * experts, hidden, width).view(tokens, experts, hidden, width)
        )
        scale_shape = (1, 1, 2 * hidden) if experts == 1 else (tokens, experts, 2 * hidden)
        self.log_scale = nn.Parameter(torch.full(scale_shape, math.log(math.expm1(1))))
        if experts > 1:
            self.router = nn.Sequential(
                nn.Linear(width, width), nn.SiLU(), nn.Linear(width, experts)
            )

    def forward(self, x: Tensor, tokens: slice) -> Tensor:
        projections = torch.einsum("btd,tedh->bteh", x, ball(self.up_gate[tokens], -2))
        scale = self.log_scale if self.experts == 1 else self.log_scale[tokens]
        up, gate = (projections * F.softplus(scale)).chunk(2, dim=-1)
        hidden = up * F.silu(math.sqrt(x.size(-1)) * gate)
        outputs = torch.einsum("bteh,tehd->bted", hidden, ball(self.down[tokens], -2))
        if self.experts > 1:
            weights = self.router(x).softmax(dim=-1)
            return unit((weights.unsqueeze(-1) * outputs).sum(dim=2))
        return unit(outputs.squeeze(2))


class Compressor(nn.Module):
    """Domain-specific query attention and GLU, plus a separate raw-event path."""

    def __init__(self, width: int, retrieve: bool):
        super().__init__()
        self.query = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.glu = nn.Sequential(nn.Linear(width, 2 * width), nn.GLU(), nn.Linear(width, width))
        self.raw = nn.Linear(width, width, bias=False) if retrieve else None

    def forward(self, query: Tensor, history: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        key, value = self.kv(history).chunk(2, dim=-1)
        weights = attention(self.query(query).unsqueeze(1), key, valid)
        token = self.glu(weights @ value)
        # A learned bias can represent cold starts. The raw path still has no valid keys.
        events = self.raw(history) if self.raw is not None else history
        return token, events


def residual(x: Tensor, update: Tensor, logit: Tensor) -> Tensor:
    alpha = 0.05 + 0.95 * logit.sigmoid()
    return unit(torch.lerp(x, update, alpha))
