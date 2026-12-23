"""Feature-only, joint and user/item-decoupled UniMixer-V2 backbones."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .layers import (
    Basis,
    Compressor,
    TokenFFN,
    attention,
    ball,
    joint_scale,
    matrices,
    residual,
    unit,
)

# User, surface, compressed video history | video, compressed audience history
USER = slice(0, 3)
ITEM = slice(3, 5)
ALL = slice(0, 5)


@dataclass(frozen=True)
class Config:
    variant: str = "ui"
    width: int = 16
    depth: int = 2
    bases: int = 4
    history: int = 8
    experts: int = 1
    tasks: tuple[str, ...] = ("click", "like")

    def __post_init__(self):
        if self.variant not in {"base", "seq", "ui"}:
            raise ValueError("variant must be base, seq or ui")
        for name in ("width", "depth", "bases", "history", "experts"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width < 2:
            raise ValueError("width must be at least two")
        if (
            not isinstance(self.tasks, (tuple, list))
            or not self.tasks
            or not all(isinstance(t, str) and t for t in self.tasks)
            or len(set(self.tasks)) != len(self.tasks)
        ):
            raise ValueError("tasks must contain distinct names")
        object.__setattr__(self, "tasks", tuple(self.tasks))


class Stream(NamedTuple):
    x: Tensor  # [batch, tokens, D]
    events: Tensor  # [batch, L, D]
    valid: Tensor  # [batch, L]


class Memory(NamedTuple):
    to_item: Tensor  # user contribution to item outputs [B, 2, D]
    keys: Tensor
    values: Tensor
    valid: Tensor


class RetrievalAttention(nn.Module):
    """Expose per-layer retrieval weights to forward hooks without caching training graphs."""

    def forward(self, queries: Tensor, keys: Tensor, valid: Tensor) -> Tensor:
        return attention(queries, keys, valid)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.width
        self.local = Basis(5, d, cfg.bases)
        self.global_mix = Basis(d, 5, cfg.bases)
        self.ffn = TokenFFN(5, d, cfg.experts)
        self.mix_logit = nn.Parameter(torch.tensor(-0.5))
        self.ffn_logit = nn.Parameter(torch.tensor(-0.5))
        self.retrieve = cfg.variant != "base"
        self.decoupled = cfg.variant == "ui"
        if self.retrieve:
            self.attention = RetrievalAttention()
            self.query = matrices(5, d, d)
            self.key = matrices(2 * cfg.history, d, d)
            self.value = matrices(2 * cfg.history, d, d)
        allowed = torch.ones(5, 5)
        if self.decoupled:
            allowed[ITEM, USER] = 0
        self.register_buffer("allowed", allowed, persistent=False)

    def look_up(
        self, state: Stream, which: slice, memory: Memory | None, owner: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x, events, valid = state
        length = events.size(1)
        positions = slice(length, 2 * length) if which == ITEM else slice(0, length)
        queries = torch.einsum("btd,tdh->bth", x, self.query[which])
        keys = torch.einsum("bld,ldh->blh", events, self.key[positions])
        values = torch.einsum("bld,ldh->blh", unit(events), ball(self.value[positions], -2))
        if memory is not None:
            # One softmax over BOTH domains for item-side queries (Eq. 21).
            keys = torch.cat([memory.keys[owner], keys], dim=1)
            values = torch.cat([memory.values[owner], values], dim=1)
            valid = torch.cat([memory.valid[owner], valid], dim=1)
        weights = self.attention(queries, keys, valid)
        return weights @ values, weights, keys, values

    def step(
        self,
        state: Stream,
        which: slice,
        local: Tensor,
        global_weight: Tensor,
        memory: Memory | None = None,
        owner: Tensor | None = None,
    ) -> tuple[Stream, Memory | None]:
        x, events, valid = state
        h = torch.einsum("btd,tdf->btf", unit(x), local[which])
        # All sources contribute to an output before any activation clipping.
        weights = global_weight[:, :, which]
        mixed = torch.einsum("btd,dtu->bud", h, weights[:, which, :])
        if memory is not None:
            mixed = mixed + memory.to_item[owner]
        update = ball(mixed)
        cache = None
        if self.retrieve:
            context, attn, keys, values = self.look_up(state, which, memory, owner)
            update = ball((update + context) / joint_scale(weights, attn))
            if which == USER:
                contribution = torch.einsum("btd,dtu->bud", h, global_weight[:, USER, ITEM])
                cache = Memory(contribution, keys, values, valid)
        o = residual(x, update, self.mix_logit)
        y = residual(o, self.ffn(o, which), self.ffn_logit)
        return Stream(y, events, valid), cache

    def forward(self, user: Stream, item: Stream, owner: Tensor) -> tuple[Stream, Stream]:
        local = ball(self.local(), -2)
        weights = ball(self.global_mix() * self.allowed, -2)
        if self.decoupled:
            # The item reads inputs to this same layer, never the updated user states.
            user, cache = self.step(user, USER, local, weights)
            item, _ = self.step(item, ITEM, local, weights, cache, owner)
            return user, item
        joint = Stream(*(torch.cat([u, i], dim=1) for u, i in zip(user, item, strict=True)))
        out, _ = self.step(joint, ALL, local, weights)
        return user._replace(x=out.x[:, USER]), item._replace(x=out.x[:, ITEM])


def group(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))


class UniMixer(nn.Module):
    """Map a packed request batch to [candidate, task] logits in input order."""

    def __init__(self, cfg: Config, sizes: dict[str, int]):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.emb = nn.ModuleDict(
            {
                key: nn.Embedding(sizes[key], d, padding_idx=0)
                for key in ("user", "tab", "video")
            }
        )
        # OOV never occurs during training when vocabularies use the full train split.
        with torch.no_grad():
            for embedding in self.emb.values():
                embedding.weight[1].zero_()
        self.groups = nn.ModuleDict({name: group(d) for name in self.emb})
        self.user_history = Compressor(d, cfg.variant != "base")
        self.audience = Compressor(d, cfg.variant != "base")
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1)) for _ in cfg.tasks
        )

    def tokenize(self, batch: dict[str, Tensor]) -> tuple[Stream, Stream]:
        u, t, v = (self.emb[k](batch[k]) for k in ("user", "tab", "video"))
        history, audience = batch["history"], batch["audience"]
        if history.size(1) != self.cfg.history or audience.size(1) != self.cfg.history:
            raise ValueError("history length must match the model configuration")
        u_token, u_events = self.user_history(u + t, self.emb["video"](history), history.ne(0))
        i_token, i_events = self.audience(v, self.emb["user"](audience), audience.ne(0))
        u_static = torch.stack([self.groups["user"](u), self.groups["tab"](t)], dim=1)
        i_static = self.groups["video"](v).unsqueeze(1)
        user = Stream(unit(torch.cat([u_static, u_token], dim=1)), u_events, history.ne(0))
        item = Stream(unit(torch.cat([i_static, i_token], dim=1)), i_events, audience.ne(0))
        return user, item

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        user, item = self.tokenize(batch)
        owner = batch["owner"]
        if self.cfg.variant != "ui":
            user = Stream(*(part[owner] for part in user))
        for block in self.blocks:
            user, item = block(user, item, owner)
        user_state = user.x[owner] if self.cfg.variant == "ui" else user.x
        pooled = unit(torch.cat([user_state, item.x], dim=1).mean(dim=1))
        return torch.cat([head(pooled) for head in self.heads], dim=-1)
