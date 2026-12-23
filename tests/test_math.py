import math

import pytest
import torch
from torch.nn import functional as F

from unimixer import Config, UniMixer
from unimixer.layers import Basis, attention, ball, joint_scale, residual, unit
from unimixer.model import ALL, Block, Stream


def test_ball_columns_and_unit_are_distinct():
    w = torch.tensor([[3.0, 0.3, 0.0], [4.0, 0.4, 0.0]])
    torch.testing.assert_close(ball(w, -2), torch.tensor([[0.6, 0.3, 0.0], [0.8, 0.4, 0.0]]))
    torch.testing.assert_close(unit(w.T)[1], torch.tensor([0.6, 0.8]))
    assert torch.isfinite(unit(w.T)).all()


def test_basis_mixes_signed_coefficients():
    b = Basis(2, 3, 2)
    with torch.no_grad():
        b.coefficients.copy_(torch.tensor([[2.0, -1.0], [-0.5, 0.0]]))
    torch.testing.assert_close(b()[0], 2 * b.bank[0] - b.bank[1])
    torch.testing.assert_close(b()[1], -0.5 * b.bank[0])


def test_mixcross_factorization_and_derivatives():
    # Directly materialize one joint row per target and channel for Eq. 17.
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float64, requires_grad=True)

    h, w, a, v = rand(2, 3, 4), rand(4, 3, 2), rand(2, 2, 5), rand(2, 5, 4)
    p = a.softmax(-1)
    split = (torch.einsum("btd,dtu->bud", h, w) + p @ v) / joint_scale(w, p)
    mixed = []
    for j in range(4):
        rows = torch.cat([w[j].T.expand(2, -1, -1), p], dim=-1)
        inputs = torch.cat([h[:, :, j], v[:, :, j]], dim=-1)
        mixed.append(torch.einsum("bts,bs->bt", ball(rows), inputs))
    dense = torch.stack(mixed, dim=-1)
    torch.testing.assert_close(split, dense)
    args = (h, w, a, v)
    g = torch.autograd.grad(split.square().sum(), args, retain_graph=True)
    ref = torch.autograd.grad(dense.square().sum(), args)
    for left, right in zip(g, ref, strict=True):
        torch.testing.assert_close(left, right)


def test_masked_and_empty_attention():
    q = torch.randn(2, 3, 4, requires_grad=True)
    k = torch.randn(2, 2, 4, requires_grad=True)
    valid = torch.tensor([[True, False], [False, False]])
    a = attention(q, k, valid)
    assert a[0, :, 0].eq(1).all() and a[0, :, 1].eq(0).all() and a[1].eq(0).all()
    a.sum().backward()
    assert k.grad.eq(0).all() and q.grad.eq(0).all()


def dense_ui(block: Block, stream: Stream):
    """Reference with repeated users, triangular masks and explicit token loops."""
    x, events, mask = stream
    local = ball(block.local(), -2)
    w = block.global_mix().clone()
    w[:, 3:, :3] = 0
    w = ball(w, -2)
    h = torch.stack([unit(x[:, t]) @ local[t] for t in range(5)], dim=1)
    mixed = torch.stack([h[:, :, j] @ w[j] for j in range(x.size(-1))], dim=2)
    q = torch.stack([x[:, t] @ block.query[t] for t in range(5)], dim=1)
    k = torch.stack([events[:, i] @ block.key[i] for i in range(events.size(1))], dim=1)
    v = torch.stack(
        [unit(events[:, i]) @ ball(block.value[i], -2) for i in range(events.size(1))], dim=1
    )
    valid = mask[:, None, :].expand(-1, 5, -1).clone()
    valid[:, :3, events.size(1) // 2 :] = False
    scores = (q @ k.mT / math.sqrt(q.size(-1))).masked_fill(~valid, -torch.inf)
    p = torch.nan_to_num(scores.softmax(-1))
    update = ball((ball(mixed) + p @ v) / joint_scale(w, p))
    o = residual(x, update, block.mix_logit)
    return residual(o, block.ffn(o, ALL), block.ffn_logit)


@pytest.mark.parametrize("experts", [1, 2])
def test_shared_user_equals_dense_triangular_attention(packed, experts):
    batch, sizes = packed
    model = UniMixer(Config(history=2, width=6, experts=experts), sizes)
    owner = batch["owner"]
    user, item = model.tokenize(batch)
    dense = Stream(*(torch.cat([u[owner], i], dim=1) for u, i in zip(user, item, strict=True)))
    for block in model.blocks:
        user, item = block(user, item, owner)
        assert user.x.shape == (2, 3, 6)
        dense = dense._replace(x=dense_ui(block, dense))
        torch.testing.assert_close(torch.cat([user.x[owner], item.x], 1), dense.x)
        torch.testing.assert_close(dense.x.norm(dim=-1), torch.ones(3, 5))


@pytest.mark.parametrize("variant", ["base", "seq", "ui"])
@pytest.mark.parametrize("experts", [1, 2])
def test_gradient_and_candidate_isolation(packed, variant, experts):
    batch, sizes = packed
    model = UniMixer(Config(history=2, variant=variant, experts=experts), sizes)
    logits = model(batch)
    assert logits.shape == (3, 2)
    F.binary_cross_entropy_with_logits(logits, batch["labels"]).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    for table in model.emb.values():
        assert table.weight.grad[0].eq(0).all()
    perm = torch.tensor([2, 1, 0])
    reordered = dict(batch)
    for key in ("owner", "audience", "video"):
        reordered[key] = batch[key][perm]
    torch.testing.assert_close(model(reordered), logits[perm])
    batch["video"][1] = 1
    batch["audience"][1] = batch["audience"][0]
    torch.testing.assert_close(model(batch)[[0, 2]], logits[[0, 2]])


def test_user_does_not_read_items(packed):
    batch, sizes = packed
    model = UniMixer(Config(history=2), sizes)
    user, item = model.tokenize(batch)
    altered = item._replace(x=-item.x, events=-item.events)
    u1, u2 = user, user
    for block in model.blocks:
        u1, item = block(u1, item, batch["owner"])
        u2, altered = block(u2, altered, batch["owner"])
        torch.testing.assert_close(u1.x, u2.x)
    assert not torch.allclose(item.x, altered.x)
