"""Property tests for exact rational RefillClock arithmetic, initial credits, and weight rescaling."""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from prefix_credit.clock import MAX_CLOCK_DENOM, RefillClock, initial_credits, rescale_admitted_weights


@pytest.mark.parametrize("c_shard", [0.9996, 0.4998, 0.3333, 1.0, 1.2, 1.5, 1.75])
def test_refill_clock_rounds_conservatively_to_bounded_rational(c_shard):
    clock = RefillClock.from_shard_rate(G=2, k_bar=2, c_shard=c_shard)
    exact = Fraction(str(c_shard))
    rate = clock.base_refill + Fraction(clock.P, clock.Q)
    assert clock.Q <= MAX_CLOCK_DENOM
    assert 0 <= exact - rate < Fraction(1, MAX_CLOCK_DENOM)
    if exact.denominator <= MAX_CLOCK_DENOM:
        assert rate == exact


def test_refill_clock_rejects_zero_and_invalid_rates():
    with pytest.raises(ValueError, match="rounded to zero"):
        RefillClock.from_shard_rate(G=16, k_bar=1, c_shard=1e-6)
    with pytest.raises(ValueError, match="Invalid"):
        RefillClock.from_shard_rate(G=4, k_bar=2, c_shard=0.0)


def test_exhaustive_exact_floor_difference_trigger():
    for Q in range(2, 33):
        for P in range(1, Q):
            clock = RefillClock(Q, P, Q)
            t = torch.arange(1, Q + 1, dtype=torch.int64)
            phi = torch.arange(Q, dtype=torch.int64)
            expected = ((P * (t[:, None] + 1) + phi) // Q) - ((P * t[:, None] + phi) // Q)
            assert torch.equal(clock.refill(t), expected)


def test_large_positions_and_int64_phases_no_overflow():
    clock = RefillClock(65537, 1, 32768)
    phases = clock.phases()
    assert phases.dtype == torch.int64
    assert phases[-1].item() == (65536 * 32768 // 65537) % 32768

    c = RefillClock(16, 3, 16)
    t = torch.tensor([2**63 - 2], dtype=torch.int64)
    assert torch.equal(c.refill(t), c.refill(t % 16))


@pytest.mark.parametrize("B_0", [1.5, 2.0, 2.0000000000000004, 3.9999999999999996, 4.9])
def test_initial_credits_exact_rational_device_generation(B_0):
    b = Fraction(str(B_0))
    for N in (1, 3, 16, 256):
        expected = [min(4, int(b + Fraction(e, N))) for e in range(N)]
        assert initial_credits(N, 4, B_0).tolist() == expected


@pytest.mark.parametrize(
    ("values", "mask", "use_logits"),
    [
        pytest.param([0.4, 0.2, 0.1], [True, False, True], False, id="unnormalized-mass-preserved"),
        pytest.param([1.0, 1e-11], [False, True], False, id="tiny-sole-survivor"),
        pytest.param([1.0, 1e-11, 3e-11], [False, True, True], False, id="multi-tiny-survivors"),
        pytest.param([1.0, 0.0], [False, True], False, id="zero-admitted-mass"),
        pytest.param([0.3, 0.2], [False, False], False, id="all-blocked"),
        pytest.param([0.0, -90.0, -91.0], [False, True, True], True, id="extreme-softmax-logit-gap"),
    ],
)
def test_rescale_admitted_weights_preserves_mass_with_exact_finite_gradients(values, mask, use_logits):
    leaf = torch.tensor([values], dtype=torch.float32, requires_grad=True)
    leaf64 = leaf.detach().double().requires_grad_()
    admitted = torch.tensor([mask], dtype=torch.bool)
    weights = leaf.softmax(-1) if use_logits else leaf
    out = rescale_admitted_weights(weights, admitted, preserve_mass=True, logits=leaf if use_logits else None)

    weights64 = leaf64.softmax(-1) if use_logits else leaf64
    orig_mass64 = weights64.sum(-1, keepdim=True)
    if use_logits:
        has_any = admitted.any(-1, keepdim=True)
        masked = torch.where(admitted, leaf64, -float("inf"))
        expected = torch.where(has_any, torch.softmax(torch.where(has_any, masked, 0.0), dim=-1) * orig_mass64, 0.0)
    else:
        kept = torch.where(admitted, weights64, 0.0)
        kept_mass = kept.sum(-1, keepdim=True)
        expected = torch.where(kept_mass > 0, kept / kept_mass.clamp_min(1e-300) * orig_mass64, 0.0)

    torch.testing.assert_close(out, expected.float(), rtol=1e-6, atol=0)
    if expected.sum() > 0:
        torch.testing.assert_close(out.sum(), weights.sum(), rtol=1e-6, atol=0)
    else:
        assert out.abs().max().item() == 0.0

    coeff = torch.arange(1.0, len(values) + 1)
    (out * coeff).sum().backward()
    (expected * coeff.double()).sum().backward()
    assert torch.isfinite(leaf.grad).all()
    torch.testing.assert_close(leaf.grad, leaf64.grad.float(), rtol=1e-5, atol=1e-6)
