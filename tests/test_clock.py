from __future__ import annotations
import pytest
import torch
from prefix_credit.clock import RefillClock, initial_credits, document_positions


@pytest.fixture
def packed():
    from prefix_credit.clock import TokenMetadata

    valid = torch.tensor([[1, 1, 1, 0, 1, 1, 1, 0, 1, 1]], dtype=torch.bool)
    bos = torch.tensor([[1, 0, 0, 0, 1, 0, 0, 0, 1, 0]], dtype=torch.bool)
    eos = torch.tensor([[0, 0, 1, 0, 0, 0, 1, 0, 0, 0]], dtype=torch.bool)
    cert = torch.tensor([[1, 1, 1, 0, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    return TokenMetadata(valid, bos, eos, cert)


def test_exhaustive_exact_trigger():
    for Q in range(1, 65):
        for P in range(1, Q + 1):
            clock = RefillClock(Q, P, Q)
            t = torch.arange(1, Q + 1, dtype=torch.int64)
            omf, f = clock.fluid(t)
            r = clock.refill(t + 1)
            assert torch.equal(omf == 0, f == 1)
            assert torch.equal(omf == 0, r == 1)
            assert not torch.signbit(omf[omf == 0]).any()
            phi = torch.arange(Q)
            expected = ((P * t[:, None] + phi) // Q) - (
                (P * (t[:, None] - 1) + phi) // Q
            )
            assert torch.equal(clock.refill(t), expected)


@pytest.mark.parametrize("Q", [8, 16, 32, 64])
def test_phase_balance(Q):
    clock = RefillClock(256, 1, Q)
    phases = clock.phases()
    assert torch.equal(phases, torch.arange(256) % Q)
    assert (clock.refill(torch.arange(1, Q + 1)).sum(-1) == 256 // Q).all()
    for start in range(256):
        for length in (10, 11, Q):
            counts = torch.bincount(phases[start : start + length].long(), minlength=Q)
            assert counts.max() - counts.min() <= 1


def test_gcd_initial_and_positions(packed):
    assert RefillClock.from_rate(256, 4, 4) == RefillClock(256, 1, 16)
    assert initial_credits(4, 4, 1.5).tolist() == [1, 1, 2, 2]
    assert initial_credits(4, 4, 4.9).tolist() == [4] * 4
    t, end = document_positions(packed, torch.tensor([73]))
    assert t.tolist() == [[1, 2, 3, 3, 1, 2, 3, 3, 1, 2]]
    assert end.item() == 2
    a, carry = document_positions(packed.slice(0, 6), torch.tensor([73]))
    b, end2 = document_positions(packed.slice(6, 10), carry)
    assert torch.equal(torch.cat((a, b), 1), t)
    assert torch.equal(end, end2)


def test_large_positions():
    c = RefillClock(16, 3, 16)
    t = torch.tensor([2**63 - 2])
    assert torch.equal(c.refill(t), c.refill(t % 16))
    assert torch.equal(c.fluid(t)[0], c.fluid(t % 16)[0])


def test_reject_inconsistent_packing():
    from prefix_credit.clock import TokenMetadata

    valid = torch.ones(1, 3, dtype=torch.bool)
    bos = torch.tensor([[1, 0, 1]], dtype=torch.bool)
    no = torch.zeros_like(valid)
    with pytest.raises(ValueError, match="EOS"):
        TokenMetadata(valid, bos, no, no).check_packing()
    with pytest.raises(ValueError, match="EOS"):
        TokenMetadata(valid, bos, no, valid).check_packing()


def test_metadata_caches_successful_checks_by_policy_and_dtype(packed):
    from prefix_credit.clock import TokenMetadata

    # Rank-1 metadata must reuse its rank-2 view across the layer stack.
    m = TokenMetadata(
        *(
            v[0]
            for v in (packed.is_valid, packed.is_bos, packed.is_eos, packed.doc_has_eos)
        )
    )
    assert m.batched() is m.batched()
    m.check_packing()
    m.check_packing(training=True)
    assert m.batched()._packing_checks == {(False, False), (True, False)}
    for dtype in (torch.int32, torch.int64):
        geometry = m.fresh_document_geometry(dtype)
        assert m.fresh_document_geometry(dtype) is geometry
        t, end, complete, ended = geometry
        expected = document_positions(m, torch.zeros(1, dtype=dtype))
        assert torch.equal(t, expected[0]) and torch.equal(end, expected[1])
        assert t.dtype == end.dtype == dtype
        assert not complete.any() and not ended.any()

    prefix = m.slice(0, 2)
    prefix.check_packing()
    prefix.check_packing(training=True, has_suffix=True)
    for _ in range(2):
        with pytest.raises(ValueError, match="reverse summary"):
            prefix.check_packing(training=True)
    # Failed checks cannot certify a later call.
    assert (True, False) not in prefix.batched()._packing_checks
    continuation = m.slice(1, 2)
    with pytest.raises(ValueError, match="forward state"):
        continuation.fresh_document_geometry(torch.int32)
    # Stateful continuation checks remain dependent on the actual state.
    continuation.check_continuation(
        torch.ones(1), torch.ones(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool)
    )
    with pytest.raises(ValueError, match="after EOS"):
        continuation.check_continuation(
            torch.ones(1),
            torch.ones(1, dtype=torch.bool),
            torch.ones(1, dtype=torch.bool),
        )


@pytest.mark.parametrize("B_0", [1.5, 2.0, 2.0000000000000004, 3.9999999999999996, 4.9])
def test_initial_credits_exact_rational_device_generation(B_0):
    from fractions import Fraction

    b = Fraction(str(B_0))
    for N in (1, 3, 16, 256):
        expected = [min(4, int(b + Fraction(e, N))) for e in range(N)]
        assert initial_credits(N, 4, B_0).tolist() == expected
