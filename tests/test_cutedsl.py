"""CPU admission law, invariant checks, and lean hardware-gated SM90 CuTeDSL tests."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest
import torch

from prefix_credit.kernels.cutedsl import (
    _CUTEDSL_CACHE,
    CreditTables,
    PrefixCreditConfig,
    cutedsl_available,
    prefix_credit_admit,
    prefix_credit_admit_ref,
    prefix_credit_decode_step,
    prefix_credit_decode_step_ref,
    prepare_cutedsl_launch,
)

gpu = pytest.mark.skipif(
    not cutedsl_available(),
    reason="requires SM90+ CUDA and nvidia-cutlass-dsl",
)


def scalar_oracle(ids, weights, tables, valid, bos, bal_in, pos_in, phase, *, renormalize=True):
    """Independent floor-difference oracle on unbounded Python integers (Eq. 1 + Algorithm 1)."""
    c = tables.config
    p = c.clock.base_refill * c.clock.Q + c.clock.P
    q = c.clock.Q
    cap = c.per_token_shard_cap or c.K
    mask = torch.zeros_like(ids, dtype=torch.bool)
    counts = torch.zeros_like(bal_in, dtype=torch.long)
    bal, pos = bal_in.clone(), pos_in.clone()
    for b, row in enumerate(ids.tolist()):
        n = int(pos[b])
        balance = bal[b].tolist()
        for t, ranks in enumerate(row):
            if not valid[b, t]:
                continue
            if bos[b, t]:
                n, balance = 0, tables.initial.tolist()
            n += 1
            s = int(phase[b] if phase.ndim == 1 else phase[b, t])
            for g in range(c.G):
                offset = g * q // c.G + s
                refill = ((n + 1) * p + offset) // q - (n * p + offset) // q
                balance[g] = min(c.B_max, balance[g] + refill)
            admitted_on_g = [0] * c.G
            for r, eid in enumerate(ranks):
                if not 0 <= eid < c.N:
                    continue
                g = int(tables.expert_to_group[eid])
                if admitted_on_g[g] < cap and balance[g] >= int(tables.thresholds[r]):
                    mask[b, t, r] = True
                    balance[g] -= 1
                    admitted_on_g[g] += 1
                    counts[b, g] += 1
        bal[b] = torch.tensor(balance, dtype=torch.int32)
        pos[b] = n
    w = torch.where(mask, weights.double(), 0.0)
    if renormalize:
        orig_mass = weights.double().sum(-1, keepdim=True)
        w_sum = w.sum(-1, keepdim=True)
        has_mass = w_sum > 0.0
        safe_denom = torch.where(has_mass, w_sum, torch.ones_like(w_sum))
        w = torch.where(has_mass, (w / safe_denom) * orig_mass, 0.0)
    return mask, w.to(weights.dtype), bal, pos, counts


def _rows(args, indices):
    return tuple(a if isinstance(a, CreditTables) else a[indices] for a in args)


@pytest.mark.parametrize("rate", [0.75, 1.0, 1.75, 2.0])
def test_every_three_token_two_rank_stream(rate):
    """Exhaustive check over all 512 three-token trajectories, BOS resets, invalid tokens, and collisions."""
    ids = torch.tensor(list(product(range(2), repeat=6))).reshape(-1, 3, 2).repeat(8, 1, 1)
    B, T, _ = ids.shape
    r = torch.arange(B)
    valid = torch.ones((B, T), dtype=torch.bool)
    valid[:, 1] = (r // 64 % 2).bool()
    bos = torch.zeros_like(valid)
    bos[:, 0], bos[:, 2] = (r // 128 % 2).bool(), (r // 256 % 2).bool()
    c = PrefixCreditConfig(2, 2, 2, rate, 7, 3.5, (1, 3), 2)
    tables = CreditTables.build(c, "cpu", [1, 0])
    bal = torch.stack((r % 8, (r + 3) % 8), 1).int()
    weights = torch.tensor([0.6, 0.2]).expand_as(ids)  # non-unit total mass 0.8
    args = (ids, weights, tables, valid, bos, bal, r + 2**54, r - 150)
    got = prefix_credit_admit_ref(*args)
    for a, b in zip(got, scalar_oracle(*args), strict=True):
        assert torch.equal(a, b)


def sample(B_max=1024, device="cpu", T=19):
    c = PrefixCreditConfig(24, 6, 4, 1.75, B_max, B_max / 2 + 0.5, (1, 2, B_max // 2 + 1, B_max), 2)
    tables = CreditTables.build(c, device, [(i * 5 + 1) % c.G for i in range(c.N)])
    gen = torch.Generator().manual_seed(93)
    B = 4
    ids = torch.randint(-1, c.N + 1, (B, T, 4), generator=gen)
    ids[..., 1] = ids[..., 0]
    weights = torch.rand(ids.shape, generator=gen)
    valid = torch.rand((B, T), generator=gen) > 0.22
    valid[-1] = False
    bos = torch.zeros_like(valid)
    bos[0, ::5], bos[1, 2::6] = True, True
    # Document-stable phase (derived from each document's own start offset, independent of batch index).
    phase = torch.where(bos & valid, torch.arange(T), -1).cummax(1).values - 22
    pos = torch.arange(B) + 2**52
    bal = tables.initial.cpu().expand(B, -1).clone()
    return tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in (ids, weights, tables, valid, bos, bal, pos, phase))


@pytest.mark.parametrize("capacity", [7, 32, 128, 1024, 2**31 - 10])
def test_chunks_decode_padding_and_packed_phase(capacity):
    args = sample(capacity)
    ids, w, tables, valid, bos, bal, pos, phase = args
    full = prefix_credit_admit_ref(*args)
    for a, b in zip(full, scalar_oracle(*args), strict=True):
        assert torch.equal(a, b)
    for boundaries in ([0, 0, 4, 5, 17, 19], list(range(20))):
        bb, pp = bal, pos
        chunks = []
        for start, stop in zip(boundaries, boundaries[1:]):
            fn = prefix_credit_decode_step_ref if stop - start == 1 else prefix_credit_admit_ref
            y = fn(
                ids[:, start:stop],
                w[:, start:stop],
                tables,
                valid[:, start:stop],
                bos[:, start:stop],
                bb,
                pp,
                phase[:, start:stop],
            )
            bb, pp = y.bal_out, y.t_doc_out
            chunks.append(y)
        assert torch.equal(torch.cat([y.admitted_mask for y in chunks], 1), full.admitted_mask)
        assert torch.equal(torch.cat([y.weights for y in chunks], 1), full.weights)
        assert torch.equal(sum(y.group_counts for y in chunks), full.group_counts)
        assert torch.equal(bb, full.bal_out) and torch.equal(pp, full.t_doc_out)


def test_batch_permutation_singleton_and_document_repacking_invariance():
    """With document-stable phases, admission is bit-identical across batch permutation, solo eval, and repacking."""
    args = sample(B_max=32, T=19)
    full = prefix_credit_admit_ref(*args)
    B = args[0].shape[0]
    for b in range(B):
        solo = prefix_credit_admit_ref(*_rows(args, [b]))
        for a, e in zip(solo, _rows(full, [b]), strict=True):
            assert torch.equal(a, e)
    perm = torch.tensor([2, 0, 3, 1])
    permuted = prefix_credit_admit_ref(*_rows(args, perm))
    for a, e in zip(permuted, _rows(full, perm), strict=True):
        assert torch.equal(a, e)

    # Pack two independent BOS-starting documents into one row vs. running them as two separate rows.
    ids, w, tables, _, _, _, _, _ = sample(B_max=32, T=12)
    doc_a_ids, doc_b_ids = ids[0:1, :5], ids[1:2, :7]
    doc_a_w, doc_b_w = w[0:1, :5], w[1:2, :7]
    valid_a, valid_b = torch.ones((1, 5), dtype=torch.bool), torch.ones((1, 7), dtype=torch.bool)
    bos_a, bos_b = torch.zeros_like(valid_a), torch.zeros_like(valid_b)
    bos_a[:, 0], bos_b[:, 0] = True, True
    phase_a, phase_b = torch.full((1, 5), 101, dtype=torch.int64), torch.full((1, 7), 202, dtype=torch.int64)
    init_bal, zero_pos = tables.initial.unsqueeze(0), torch.zeros(1, dtype=torch.int64)

    res_a = prefix_credit_admit_ref(doc_a_ids, doc_a_w, tables, valid_a, bos_a, init_bal, zero_pos, phase_a)
    res_b = prefix_credit_admit_ref(doc_b_ids, doc_b_w, tables, valid_b, bos_b, init_bal, zero_pos, phase_b)
    packed = prefix_credit_admit_ref(
        torch.cat([doc_a_ids, doc_b_ids], dim=1),
        torch.cat([doc_a_w, doc_b_w], dim=1),
        tables,
        torch.cat([valid_a, valid_b], dim=1),
        torch.cat([bos_a, bos_b], dim=1),
        init_bal,
        zero_pos,
        torch.cat([phase_a, phase_b], dim=1),
    )
    assert torch.equal(packed.admitted_mask[:, :5], res_a.admitted_mask)
    assert torch.equal(packed.admitted_mask[:, 5:], res_b.admitted_mask)
    assert torch.equal(packed.weights[:, :5], res_a.weights)
    assert torch.equal(packed.weights[:, 5:], res_b.weights)


def test_config_validation_and_auto_backend_fallback(monkeypatch):
    with pytest.raises(ValueError, match="nondecreasing"):
        PrefixCreditConfig(16, 4, 4, 1.5, 7, 2.5, (7, 1, 1, 1), 2)
    with pytest.raises(ValueError, match="int32"):
        PrefixCreditConfig(4, 2, 2, 1.5, 2**31 - 1, 0.0)

    # backend="auto" falls back cleanly to pure-PyTorch reference on CPU and when CuTeDSL is unavailable.
    args = sample(B_max=32, T=8)
    expected = prefix_credit_admit_ref(*args)
    for a, b in zip(prefix_credit_admit(*args, backend="auto"), expected, strict=True):
        assert torch.equal(a, b)
    monkeypatch.setattr("prefix_credit.kernels.cutedsl.cutedsl_available", lambda device=None: False)
    with pytest.raises(RuntimeError, match="SM90"):
        prefix_credit_admit(*args, backend="cutedsl")


@pytest.mark.parametrize(
    ("spec", "S", "T", "experts_per_group", "switch_every"),
    [
        pytest.param(PrefixCreditConfig(32, 8, 4, 1.5, 13, 13), 7, 53, 4, 11, id="uncapped"),
        pytest.param(PrefixCreditConfig(32, 8, 4, 1.5, 13, 13, per_token_shard_cap=2), 7, 53, 4, 11, id="cap-2"),
        pytest.param(PrefixCreditConfig(1, 1, 1, 0.9996, 1, 0.0, (1,), 1), 1, 10000, 1, 0, id="c0.9996-T10000"),
    ],
)
def test_proposition_one_exact_integer_window_and_decode_bounds(spec, S, T, experts_per_group, switch_every):
    table = CreditTables.build(spec, "cpu")
    group = torch.arange(T) // switch_every % 2 if switch_every > 0 else torch.zeros(T, dtype=torch.int64)
    ids = (group[:, None] * experts_per_group + torch.arange(spec.K) % experts_per_group).expand(S, T, spec.K).contiguous()
    valid = torch.ones((S, T), dtype=torch.bool)
    bos = torch.zeros_like(valid)
    bos[:, 0] = True
    phase = torch.arange(S)
    out = prefix_credit_admit_ref(
        ids, torch.ones_like(ids).float(), table, valid, bos, table.initial.expand(S, -1), phase * 0, phase
    )
    loads = torch.zeros(S, T, spec.G, dtype=torch.int64).scatter_add_(2, ids // experts_per_group, out.admitted_mask.long())
    assert loads.max() <= (spec.per_token_shard_cap or spec.K)

    # Proposition 1 in exact integer arithmetic: never exceeded even over 10,000 hot tokens.
    rate = Fraction(str(spec.c_shard)) * spec.K / spec.G
    prefix = torch.nn.functional.pad(loads.cumsum(1), (0, 0, 1, 0))
    slack = rate.denominator * prefix - rate.numerator * torch.arange(T + 1)[:, None]
    assert (slack - slack.cummin(1).values).max() <= rate.denominator * (spec.B_max + 1)
    assert slack.max() <= rate.denominator * (int(table.initial.max()) + 1)

    if T < 100:
        # Prefix causality: changing inputs from t=17 onward leaves [0, 17) identical.
        changed = ids.clone()
        changed[:, 17:] = (changed[:, 17:] + experts_per_group) % spec.N
        alt = prefix_credit_admit_ref(
            changed, torch.ones_like(ids).float(), table, valid, bos, table.initial.expand(S, -1), phase * 0, phase
        )
        assert torch.equal(out.admitted_mask[:, :17], alt.admitted_mask[:, :17])


def test_reference_decode_replay_input_ownership():
    args = sample(T=1)
    bal, pos = args[5:7]
    saved = bal.clone(), pos.clone()
    a, b = prefix_credit_decode_step_ref(*args), prefix_credit_decode_step_ref(*args)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
        assert x.data_ptr() != y.data_ptr()
    assert torch.equal(bal, saved[0]) and torch.equal(pos, saved[1])
    assert a.bal_out.data_ptr() != bal.data_ptr() and a.t_doc_out.data_ptr() != pos.data_ptr()


def boundary_case(T, capacity, cap, packed=True):
    c = PrefixCreditConfig(15, 5, 4, 1.75, capacity, capacity / 2, (1, 1, min(2, capacity), capacity), cap)
    tables = CreditTables.build(c, "cpu", [(i * 3 + 1) % c.G for i in range(c.N)])
    gen = torch.Generator().manual_seed(503 + T)
    B = 3
    ids = torch.randint(-1, c.N + 1, (B, T, c.K), generator=gen)
    ids[..., 1] = ids[..., 0]
    ids[..., 2] = (ids[..., 0] + c.G) % c.N
    valid = torch.rand(B, T, generator=gen) > 0.15
    valid[-1] = False
    if T >= 128:
        valid[0, 64:128] = False
    bos = torch.zeros_like(valid)
    for i in (7, 31, 63, 64, 65, 127, 128):
        if i < T:
            bos[:, i] = True
            valid[1, i] = True
    bos[0] = ~valid[0]
    phase = torch.randint(-1024, 1024, (B, T), generator=gen) - 2**55
    phase[0] += 2**57
    if not packed:
        phase = phase[:, 0]
    pos = torch.tensor([2**57 + 3, 2**43 - 1, 2**61])
    bal = torch.randint(capacity + 1, (B, c.G), generator=gen, dtype=torch.int32)
    return ids, torch.rand(ids.shape, generator=gen), tables, valid, bos, bal, pos, phase


def cpu_chunk_transitions(inputs):
    """Pure-PyTorch 64-token chunk LUT composition check (zero NumPy dependency)."""
    ids, _, tables, valid, bos, bal, pos, phase = inputs
    B, T, K = ids.shape
    c = tables.config
    cap = c.per_token_shard_cap or K
    p, q = c.clock.P, c.clock.Q
    offset = torch.arange(c.G, dtype=torch.int64) * q // c.G
    mask = torch.zeros((B, T, K), dtype=torch.bool)
    counts = torch.zeros((B, c.G), dtype=torch.int64)
    end = bal.clone()
    positions = pos.tolist()
    groups = tables.expert_to_group[ids.clamp(0, c.N - 1)].clone()
    groups[(ids < 0) | (ids >= c.N)] = -1
    thresholds = tables.thresholds.tolist()
    initial = tables.initial.to(torch.int64)[:, None]

    for b in range(B):
        chunks = []
        n = positions[b]
        for start in range(0, T, 64):
            tokens = []
            remainder = (n % q) * p % q
            for t in range(start, min(start + 64, T)):
                if not valid[b, t]:
                    continue
                reset = bool(bos[b, t])
                if reset:
                    n, remainder = 0, 0
                n += 1
                remainder += p
                if remainder >= q:
                    remainder -= q
                sp = int(phase[b, t] if phase.ndim == 2 else phase[b]) % q
                residue = remainder + sp
                if residue >= q:
                    residue -= q
                g_res = residue + offset
                g_res = g_res - q * (g_res >= q).long()
                ref = c.clock.base_refill + (g_res >= q - p).long()
                tokens.append((t, reset, ref[:, None]))
            chunks.append(tokens)
        positions[b] = n

        def replay(tokens, state, emit):
            state = state.clone()
            for t, reset, refill in tokens:
                base_state = initial.expand_as(state) if reset else state
                state = torch.clamp_max(base_state + refill, c.B_max)
                admitted_on_g = [torch.zeros(state.shape[1], dtype=torch.int64) for _ in range(c.G)]
                for r, g in enumerate(groups[b, t].tolist()):
                    if g < 0:
                        continue
                    take = (admitted_on_g[g] < cap) & (state[g] >= thresholds[r])
                    admitted_on_g[g] += take.long()
                    state[g] -= take.long()
                    if emit:
                        mask[b, t, r] = bool(take[0])
                        counts[b, g] += int(take[0])
            return state

        states = torch.arange(c.B_max + 1, dtype=torch.int64).unsqueeze(0).expand(c.G, -1)
        luts = [replay(tokens, states, False) for tokens in chunks]
        for tokens, lut in zip(chunks, luts, strict=True):
            entry = end[b].to(torch.int64).clone()
            end[b] = lut[torch.arange(c.G), entry].to(torch.int32)
            assert torch.equal(replay(tokens, entry[:, None], True)[:, 0], end[b].to(torch.int64))
    return mask, end, torch.tensor(positions, dtype=torch.int64), counts


BOUNDARIES = [
    (T, capacity, (None, 1, 2)[(ti + ci) % 3], (ti + ci) % 2 == 0)
    for ti, T in enumerate((1, 63, 64, 65, 128, 129, 256))
    for ci, capacity in enumerate((7, 32, 64, 127, 200))
]


@pytest.mark.parametrize("T,capacity,cap,renorm", BOUNDARIES)
def test_chunk_lut_composition_on_cpu(T, capacity, cap, renorm):
    inputs = boundary_case(T, capacity, cap, packed=renorm)
    expected = scalar_oracle(*inputs, renormalize=renorm)
    mask, balance, pos, counts = cpu_chunk_transitions(inputs)
    for a, b in zip((mask, balance, pos, counts), (expected[0], *expected[2:]), strict=True):
        assert torch.equal(a, b)
    result = prefix_credit_admit_ref(*inputs, renormalize=renorm)
    for a, b in zip(result, (mask, expected[1], balance, pos, counts), strict=True):
        assert torch.equal(a, b)


def test_profiler_detects_stale_binding_on_cpu(monkeypatch):
    from benchmarks import benchmark_cutedsl as profiler

    inputs = boundary_case(65, 64, None)

    def bind(*args, decode):
        expected = prefix_credit_admit_ref(*args)
        out = type(expected)(*(torch.empty_like(x) for x in expected))

        def launch():
            for dest, value in zip(out, expected, strict=True):
                dest.copy_(value)
            return out

        return launch, out

    monkeypatch.setattr(profiler, "prepare_cutedsl_launch", bind)
    profiler.verify_replay(inputs, False)

    first = bind(*inputs, decode=False)
    monkeypatch.setattr(profiler, "prepare_cutedsl_launch", lambda *args, **kwargs: first)
    with pytest.raises(AssertionError):
        profiler.verify_replay(inputs, False)


# Lean GPU suite: representative shapes + dynamic-(B,T) cache reuse + singleton strides + OOB clamp + CUDA Graph.
GPU_CASES = [
    pytest.param(1, 64, 2, True, id="decode-T1"),
    pytest.param(130, 64, 2, True, id="prefill-chunked-T130"),
    pytest.param(129, 127, 1, False, id="prefill-bmax127-no-renorm"),
    pytest.param(65, 200, None, True, id="prefill-sequential-bmax200"),
]


@gpu
@pytest.mark.parametrize("T,capacity,cap,renorm", GPU_CASES)
def test_native_cutedsl_parity_and_autograd(T, capacity, cap, renorm):
    from benchmarks.benchmark_cutedsl import copy_inputs

    cpu = boundary_case(T, capacity, cap, packed=(T + capacity) % 2 == 0)
    args = copy_inputs(cpu, "cuda")
    cpu[1].requires_grad_()
    args[1].requires_grad_()
    expected = prefix_credit_admit_ref(*cpu, renormalize=renorm)
    actual = prefix_credit_admit(*args, backend="cutedsl", decode=T == 1, renormalize=renorm)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x.cpu(), y, rtol=2e-6 if x.is_floating_point() else 0, atol=1e-7)
    coeff = torch.arange(cpu[1].numel()).reshape_as(cpu[1]).float() % 7
    (actual.weights * coeff.cuda()).sum().backward()
    (expected.weights * coeff).sum().backward()
    torch.testing.assert_close(args[1].grad.cpu(), cpu[1].grad, rtol=2e-5, atol=2e-5)


@gpu
def test_native_dynamic_shapes_cache_reuse_singleton_strides_and_oob_clamp():
    """One prefill and one decode compile cover all (B, T), broadcast/singleton strides, and OOB balances."""
    from benchmarks.benchmark_cutedsl import assert_result, copy_inputs

    # Prefill dynamic (B, T) cache reuse: (3, 130) -> (2, 64) -> broadcast phase -> OOB bal_in clamp.
    cpu130 = boundary_case(130, 64, 2, packed=True)
    gpu130 = copy_inputs(cpu130, "cuda")
    assert_result(prefix_credit_admit(*gpu130, backend="cutedsl"), prefix_credit_admit_ref(*cpu130))
    snapshot = dict(_CUTEDSL_CACHE)

    cpu64 = _rows(boundary_case(64, 64, 2, packed=False), [0, 2])
    gpu64 = copy_inputs(cpu64, "cuda")
    assert_result(prefix_credit_admit(*gpu64, backend="cutedsl"), prefix_credit_admit_ref(*cpu64))
    assert dict(_CUTEDSL_CACHE) == snapshot

    # Out-of-range carried balance clamps on device into [0, B_max] across prefill, decode, and reference.
    ids, w, tables, valid, bos, bal, pos, phase = gpu130
    oob_bal = bal + torch.tensor([-40, 40, -10, 90, 0], dtype=torch.int32, device="cuda")
    oob_cpu = (*cpu130[:5], oob_bal.cpu(), *cpu130[6:])
    assert_result(
        prefix_credit_admit(ids, w, tables, valid, bos, oob_bal, pos, phase, backend="cutedsl"),
        prefix_credit_admit_ref(*oob_cpu),
    )

    # Prepared replay keeps 1-D seq_phase[B] live-aliased so in-place phase updates take effect on replay.
    live_phase = torch.zeros(cpu130[0].shape[0], dtype=torch.int64, device="cuda")
    launch_live, out_live = prepare_cutedsl_launch(ids, w, tables, valid, bos, bal, pos, live_phase)
    launch_live()
    assert_result(out_live, prefix_credit_admit_ref(*cpu130[:7], live_phase.cpu()))
    live_phase.fill_(3)
    launch_live()
    assert_result(out_live, prefix_credit_admit_ref(*cpu130[:7], live_phase.cpu()))

    # Subnormal-safe native rescaling: [1.0, 1e-40] with rank 0 blocked rescales to [0.0, 1.0] (no inf/NaN).
    c_sub = PrefixCreditConfig(2, 2, 2, 0.25, 2, 0.0, (1, 1), 1)
    t_sub = CreditTables.build(c_sub, "cuda")
    for T_sub in (1, 3):
        ids_s = torch.tensor([0, 1], device="cuda", dtype=torch.int32).expand(1, T_sub, 2).contiguous()
        w_s = torch.tensor([1.0, 1e-40], device="cuda", dtype=torch.float32).expand(1, T_sub, 2).contiguous()
        v_s = torch.ones((1, T_sub), dtype=torch.bool, device="cuda")
        b_s = torch.zeros_like(v_s)
        bal_s = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
        pos_s = torch.zeros(1, dtype=torch.int64, device="cuda")
        ph_s = torch.zeros(1, dtype=torch.int64, device="cuda")
        res_s = prefix_credit_admit(ids_s, w_s, t_sub, v_s, b_s, bal_s, pos_s, ph_s, decode=T_sub == 1, backend="cutedsl")
        assert torch.isfinite(res_s.weights).all()
        assert res_s.admitted_mask[0, 0].tolist() == [False, True]
        torch.testing.assert_close(res_s.weights[0, 0], torch.tensor([0.0, 1.0], device="cuda"), rtol=1e-6, atol=0)

    # Decode singleton non-unit strides ((1, 0) broadcast slice and (2,) 1-D slice) normalize cleanly without recompile.
    cpu1 = boundary_case(1, 64, 2, packed=True)
    gpu1 = copy_inputs(cpu1, "cuda")
    assert_result(prefix_credit_decode_step(*gpu1, backend="cutedsl"), prefix_credit_decode_step_ref(*cpu1))
    dec_snapshot = dict(_CUTEDSL_CACHE)
    row_cpu = _rows(cpu1, [0])
    ids1, w1, t1, v1, b1, bal1, pos1, ph1 = _rows(gpu1, [0])
    strided_phase = ph1.expand(1, 3)[:, :1]
    strided_pos = torch.repeat_interleave(pos1, 2)[::2]
    assert strided_phase.stride() == (1, 0) and strided_pos.stride() == (2,)
    assert_result(
        prefix_credit_decode_step(ids1, w1, t1, v1, b1, bal1, strided_pos, strided_phase, backend="cutedsl"),
        prefix_credit_decode_step_ref(*row_cpu),
    )
    assert dict(_CUTEDSL_CACHE) == dec_snapshot


@gpu
@pytest.mark.parametrize("decode,T", [(False, 19), (True, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_pointer_replay_cudagraph_and_nondefault_stream(decode, T, dtype):
    cpu = list(sample(B_max=64, T=T))
    with torch.cuda.stream(torch.cuda.Stream()):
        ids, w, tables, valid, bos, bal, pos, phase = cpu
        w = w.to(dtype)
        native_tables = CreditTables.build(tables.config, "cuda", tables.expert_to_group)
        args = (
            ids.cuda(),
            w.cuda(),
            native_tables,
            valid.cuda(),
            bos.cuda(),
            bal.cuda(),
            pos.cuda(),
            phase.cuda(),
        )
        expected = prefix_credit_admit_ref(ids, w, tables, valid, bos, bal, pos, phase)
        launch, result = prepare_cutedsl_launch(*args, decode=decode)
        originals = [x.clone() for x in args if isinstance(x, torch.Tensor)]
        launch()
        snapshot = [x.clone() for x in result]
        for tensor in result:
            if tensor.dtype == torch.bool:
                tensor.logical_not_()
            else:
                tensor.fill_(-1)
        launch()
        torch.cuda.synchronize()
        for a, b in zip(snapshot, result, strict=True):
            assert torch.equal(a, b)
        for a, b in zip(originals, [x for x in args if isinstance(x, torch.Tensor)], strict=True):
            assert torch.equal(a, b)
        for a, b in zip(expected, result, strict=True):
            if a.is_floating_point():
                torch.testing.assert_close(a, b.cpu(), rtol=2e-6 if dtype == torch.float32 else 0.01, atol=1e-6)
            else:
                assert torch.equal(a, b.cpu())
        # Verify pre-bound launch captures and replays bit-identically inside a CUDA Graph on the bound stream.
        if dtype == torch.float32:
            graph = torch.cuda.CUDAGraph()
            capture_stream = torch.cuda.current_stream()
            with torch.cuda.graph(graph, stream=capture_stream):
                launch()
            for tensor in result:
                if tensor.dtype == torch.bool:
                    tensor.logical_not_()
                else:
                    tensor.fill_(-1)
            graph.replay()
            torch.cuda.synchronize()
            for a, b in zip(snapshot, result, strict=True):
                assert torch.equal(a, b)


@gpu
def test_partial_second_warp_decode_and_long_clock_parity():
    from benchmarks.benchmark_cutedsl import assert_result, copy_inputs

    # G=37 spans 5 decode 8-group tiles with a partial final tile; carried decode matches prefill.
    c = PrefixCreditConfig(111, 37, 5, 7.4, 127, 63.5, (1, 2, 3, 4, 5), 2)
    tables = CreditTables.build(c, "cuda", [(i * 7) % 37 for i in range(c.N)])
    B, T = 3, 9
    ids = (torch.arange(B * T * 5, device="cuda").reshape(B, T, 5) * 13) % c.N
    w = torch.rand_like(ids, dtype=torch.float16)
    valid = torch.ones(B, T, dtype=torch.bool, device="cuda")
    bos = torch.zeros_like(valid)
    valid[2, ::2] = False
    bos[0, 3] = True
    phase = torch.tensor([0, -3, 17], device="cuda")
    bal, pos = tables.initial.expand(B, -1).clone(), torch.arange(B, device="cuda") + 2**58
    args = (ids, w, tables, valid, bos, bal, pos, phase)
    full = prefix_credit_admit(*args, backend="cutedsl")
    ref = prefix_credit_admit_ref(*args)
    assert torch.equal(full.bal_out, ref.bal_out)
    counts = torch.zeros_like(full.group_counts)
    for t in range(T):
        step = prefix_credit_decode_step(
            ids[:, t : t + 1], w[:, t : t + 1], tables, valid[:, t : t + 1], bos[:, t : t + 1], bal, pos, phase
        )
        assert torch.equal(step.admitted_mask, full.admitted_mask[:, t : t + 1])
        assert torch.equal(step.weights, full.weights[:, t : t + 1])
        counts += step.group_counts
        bal, pos = step.bal_out, step.t_doc_out
    assert torch.equal(counts, full.group_counts) and torch.equal(pos, full.t_doc_out) and torch.equal(bal, full.bal_out)

    # Long sequence T=2113 (>32 chunks, multi-tile clock_starts) + K=33 (>WARP_SIZE) fallback to prefill scan.
    for T_long, K_long, cap_long in ((2113, 4, 64), (1, 33, 200)):
        c2 = PrefixCreditConfig(41, 7, K_long, 1.0, cap_long, 2, per_token_shard_cap=2)
        t2 = CreditTables.build(c2, "cpu", [(3 * i) % c2.G for i in range(c2.N)])
        ids2 = (torch.arange(T_long * K_long).reshape(1, T_long, K_long) * 11) % c2.N
        v2 = torch.ones(1, T_long, dtype=torch.bool)
        v2[:, 111::27] = False
        b2 = torch.zeros_like(v2)
        b2[:, 2050::23] = True
        p2 = torch.arange(T_long).reshape(1, T_long) - 2**61
        a2 = (ids2, torch.ones_like(ids2).float(), t2, v2, b2, t2.initial[None, :], torch.tensor([2**62 - 4]), p2)
        assert_result(prefix_credit_admit(*copy_inputs(a2, "cuda"), backend="cutedsl"), prefix_credit_admit_ref(*a2))


@pytest.mark.parametrize("T,capacity", [(1, 64), (2048, 64), (129, 200)])
def test_sm100a_compile_without_device(T, capacity):
    """Compiles dynamic-layout decode, chunked prefill, and sequential prefill targeting Blackwell sm_100a."""
    import prefix_credit.kernels.cutedsl as native

    if native.cute is None:
        pytest.skip("requires nvidia-cutlass-dsl")
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    dsl = native.cutlass
    B, G, K, N = 4, 16, 8, 128
    C = (T + 63) // 64

    def tensor(dtype, *shape):
        strides = torch.empty(shape, device="meta").stride()
        return make_fake_tensor(dtype, tuple(shape), tuple(strides), assumed_align=1)

    u8, i32, i64 = dsl.Uint8, dsl.Int32, dsl.Int64
    ids, w = tensor(i64, B, T, K), tensor(dsl.Float32, B, T, K)
    io = (
        ids,
        tensor(u8, B, T),
        tensor(u8, B, T),
        tensor(i32, N),
        tensor(i32, G),
        tensor(i32, K),
        tensor(i32, B, G),
        tensor(i64, B),
        tensor(i64, B, T),
        tensor(u8, B, T, K),
        tensor(i32, B, G),
        tensor(i64, B),
        tensor(i64, B, G),
    )
    chunked = T > 1 and capacity <= 127
    scratch = ()
    if T > 1:
        scratch = (tensor(i32, B, T, K), tensor(i32, B, T), tensor(i32, B, C), tensor(i32, B, C))
    if chunked:
        scratch += (tensor(u8, B, G, C, capacity + 1), tensor(u8, B, G, C), tensor(i32, B, G, C))
    rule = native.ScanRule(capacity, 2, 0, 5, 7, K, G)
    out = tensor(dsl.Float32, B, T, K)
    if T == 1:
        entry, args = native._launch_decode, (io, w, out, rule, True)
    else:
        entry, args = native._launch_prefill, (io, w, out, scratch, rule, chunked, True)
    native.cute.compile(entry, *args, make_fake_stream(), options="--gpu-arch sm_100a")
