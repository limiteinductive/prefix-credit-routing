"""CPU admission law, invariant checks, and hardware-gated SM90 CuTeDSL replay tests."""

from itertools import product

import pytest
import torch

from prefix_credit.kernels.cutedsl import (
    CreditTables,
    PrefixCreditConfig,
    cutedsl_available,
    prefix_credit_admit,
    prefix_credit_admit_ref,
    prefix_credit_decode_step_ref,
    prepare_cutedsl_launch,
)


def scalar_oracle(ids, weights, tables, valid, bos, bal_in, pos_in, phase):
    """Direct floor differences on unbounded Python integers, no production refill helper."""
    c = tables.config
    p = c.clock.base_refill * c.clock.Q + c.clock.P
    q = c.clock.Q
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
            seen = [0] * c.G
            for r, eid in enumerate(ranks):
                if not 0 <= eid < c.N:
                    continue
                g = int(tables.expert_to_group[eid])
                seen[g] += 1
                if seen[g] <= (c.per_token_shard_cap or c.K) and balance[g] >= int(tables.thresholds[r]):
                    mask[b, t, r] = True
                    balance[g] -= 1
                    counts[b, g] += 1
        bal[b] = torch.tensor(balance)
        pos[b] = n
    w = torch.where(mask, weights.float(), 0.0)
    return mask, (w / w.sum(-1, keepdim=True).clamp_min(1e-9)).to(weights.dtype), bal, pos, counts


@pytest.mark.parametrize("rate", [0.75, 1.0, 1.75, 2.0])
def test_every_three_token_two_rank_stream(rate):
    # All eight initial/reset/continuation cases across all length-three lists
    # of two group IDs per rank, including collisions.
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
    weights = torch.tensor([0.75, 0.25]).expand_as(ids)
    args = (ids, weights, tables, valid, bos, bal, r + 2**54, r - 150)
    got = prefix_credit_admit_ref(*args)
    for a, b in zip(got, scalar_oracle(*args)):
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
    phase = torch.where(bos & valid, torch.arange(T), -1).cummax(1).values - 22
    pos = torch.arange(B) + 2**52
    bal = tables.initial.cpu().expand(B, -1).clone()
    return (
        ids.to(device),
        weights.to(device),
        tables,
        valid.to(device),
        bos.to(device),
        bal.to(device),
        pos.to(device),
        phase.to(device),
    )


@pytest.mark.parametrize("capacity", [7, 32, 128, 1024, 2**31 - 1])
def test_chunks_decode_padding_and_packed_phase(capacity):
    args = sample(capacity)
    ids, w, tables, valid, bos, bal, pos, phase = args
    full = prefix_credit_admit_ref(*args)
    for a, b in zip(full, scalar_oracle(*args)):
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


def test_retrofit_parity_and_nonmonotone_thresholds_rejected():
    with pytest.raises(ValueError, match="nondecreasing"):
        PrefixCreditConfig(16, 4, 4, 1.5, 7, 2.5, (7, 1, 1, 1), 2)
    with pytest.raises(ValueError, match="nondecreasing"):
        PrefixCreditConfig(16, 4, 3, 1.5, 7, 2.5, (1, 3, 1), 2)

    c = PrefixCreditConfig(16, 4, 4, 1.5, 7, 2.5, (1, 2, 4, 7), 2)
    tables = CreditTables.build(c, "cpu")
    ids = torch.tensor([0, 1, 2, 3]).expand(2, 13, 4)
    w = torch.tensor([0.4, 0.3, 0.2, 0.1]).expand_as(ids)
    valid = torch.ones((2, 13), dtype=torch.bool)
    bos = torch.zeros_like(valid)
    bos[:, 0] = True
    valid[0, 5] = False
    bos[1, 7] = True
    phase = torch.tensor([-1, 2])
    args = (ids, w, tables, valid, bos, tables.initial.expand(2, -1), torch.zeros_like(phase), phase)
    exp_m, exp_w, exp_b, exp_p, _ = scalar_oracle(*args)
    got = prefix_credit_admit_ref(*args)
    assert torch.equal(got.admitted_mask, exp_m)
    torch.testing.assert_close(got.weights, exp_w, rtol=1e-6, atol=1e-6)
    assert torch.equal(got.bal_out, exp_b) and torch.equal(got.t_doc_out, exp_p)
    # Under nondecreasing thresholds, counting admitted vs. all prior proposals on g is identical.
    assert got.admitted_mask[0, 0].tolist() == [True, True, False, False]


@pytest.mark.parametrize("cap", [None, 2])
def test_proposition_one_all_windows_and_decode(cap):
    S, T = 7, 53
    c = PrefixCreditConfig(32, 8, 4, 1.5, 13, 13, per_token_shard_cap=cap)
    table = CreditTables.build(c, "cpu")
    ids = (torch.arange(4) + 4 * (torch.arange(T) // 11 % 2)[:, None]).expand(S, T, 4)
    phase = torch.arange(S)
    valid = torch.ones((S, T), dtype=torch.bool)
    bos = torch.zeros_like(valid)
    bos[:, 0] = True
    out = prefix_credit_admit_ref(
        ids, torch.ones_like(ids).float(), table, valid, bos, table.initial.expand(S, -1), phase * 0, phase
    )
    loads = torch.zeros(S, T, c.G, dtype=torch.int64).scatter_add_(2, ids // 4, out.admitted_mask.long())
    if cap:
        assert loads.sum(0).max() <= cap * S
        assert loads.sum(0).max() == cap * S
    prefix = torch.nn.functional.pad(loads.cumsum(1), (0, 0, 1, 0))
    for W in range(1, T + 1):
        assert (prefix[:, W:] - prefix[:, :-W]).max() <= c.B_max + 1 + W * c.c_shard * c.K / c.G
    # Replace a suffix with a different hot shard.
    changed = ids.clone()
    changed[:, 17:] += 8
    alt = prefix_credit_admit_ref(
        changed,
        torch.ones_like(ids).float(),
        table,
        valid,
        bos,
        table.initial.expand(S, -1),
        phase * 0,
        phase,
    )
    assert torch.equal(out.admitted_mask[:, :17], alt.admitted_mask[:, :17])


def test_reference_decode_replay_input_ownership():
    args = sample(T=1)
    bal, pos = args[5:7]
    saved = bal.clone(), pos.clone()
    a, b = prefix_credit_decode_step_ref(*args), prefix_credit_decode_step_ref(*args)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
        assert x.data_ptr() != y.data_ptr()
    assert torch.equal(bal, saved[0]) and torch.equal(pos, saved[1])
    assert a.bal_out.data_ptr() != bal.data_ptr() and a.t_doc_out.data_ptr() != pos.data_ptr()


gpu = pytest.mark.skipif(
    not cutedsl_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires SM90+ CUDA and cutlass.cute",
)


@gpu
@pytest.mark.parametrize("decode,T", [(False, 19), (True, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_ncu_exact_same_pointers_replay_and_grad(decode, T, dtype):
    cpu = list(sample(T=T))
    # Repeat on an explicit non-default CUDA stream. Padding includes invalid expert IDs.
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
        for a, b in zip(snapshot, result):
            assert torch.equal(a, b)
        for a, b in zip(originals, [x for x in args if isinstance(x, torch.Tensor)]):
            assert torch.equal(a, b)
        assert args[5].data_ptr() != result.bal_out.data_ptr()
        assert args[6].data_ptr() != result.t_doc_out.data_ptr()
        for a, b in zip(expected, result):
            if a.is_floating_point():
                torch.testing.assert_close(
                    a, b.cpu(), rtol=2e-6 if dtype == torch.float32 else 0.008, atol=1e-7
                )
            else:
                assert torch.equal(a, b.cpu())
        wg = args[1].requires_grad_()
        y = prefix_credit_admit(*args, decode=decode, backend="cutedsl")
        cpu_w = w.requires_grad_()
        ref = prefix_credit_admit_ref(ids, cpu_w, tables, valid, bos, bal, pos, phase)
        coeff = torch.arange(w.numel(), dtype=torch.float32).view_as(w) % 7
        (y.weights * coeff.cuda()).sum().backward()
        (ref.weights * coeff).sum().backward()
        torch.testing.assert_close(wg.grad.cpu(), cpu_w.grad, atol=2e-5, rtol=0.008)


@gpu
def test_partial_second_warp_decode_matches_native_prefill():
    from prefix_credit.kernels.cutedsl import prefix_credit_decode_step

    c = PrefixCreditConfig(111, 37, 5, 7.4, 2**31 - 1, 2**31 - 1, (1, 2, 3, 4, 5), 2)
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
    args = ids, w, tables, valid, bos, bal, pos, phase
    full = prefix_credit_admit(*args)
    ref = prefix_credit_admit_ref(*args)
    assert torch.equal(full.bal_out, ref.bal_out)
    counts = torch.zeros_like(full.group_counts)
    for t in range(T):
        step = prefix_credit_decode_step(
            ids[:, t : t + 1],
            w[:, t : t + 1],
            tables,
            valid[:, t : t + 1],
            bos[:, t : t + 1],
            bal,
            pos,
            phase,
        )
        assert torch.equal(step.admitted_mask, full.admitted_mask[:, t : t + 1])
        assert torch.equal(step.weights, full.weights[:, t : t + 1])
        counts += step.group_counts
        bal, pos = step.bal_out, step.t_doc_out
    assert torch.equal(counts, full.group_counts) and torch.equal(pos, full.t_doc_out)
    assert torch.equal(bal, full.bal_out)


@pytest.mark.parametrize("renormalize", [False, True])
def test_native_weight_backward_matches_torch_on_cpu(renormalize):
    from prefix_credit.kernels.cutedsl import _WeightGradient, _combine

    # Include an empty token, a floor-clamped sum, and an actual two-way competition.
    mask = torch.tensor([[False, False], [True, False], [True, True], [True, False]])
    w = torch.tensor([[0.3, 0.2], [1e-11, 0.4], [0.2, 0.7], [0.0, 0.0]], requires_grad=True)
    coeff = torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.5, 1.0], [1.0, 0.0]])
    expected = _combine(w, mask, renormalize)
    native = _WeightGradient.apply(w, mask, expected.detach(), renormalize)
    (actual,) = torch.autograd.grad(native, w, coeff)
    (reference,) = torch.autograd.grad(expected, w, coeff)
    torch.testing.assert_close(actual, reference)


def boundary_case(T, capacity, cap, packed=True):
    # Odd denominator makes truncating a 64-bit input before taking its
    # residue observable. Tails straddle both warp and chunk boundaries.
    c = PrefixCreditConfig(15, 5, 4, 1.75, capacity, capacity / 2, (1, 1, min(2, capacity), capacity), cap)
    tables = CreditTables.build(c, "cpu", [(i * 3 + 1) % c.G for i in range(c.N)])
    gen = torch.Generator().manual_seed(503 + T)
    B = 3
    ids = torch.randint(-1, c.N + 1, (B, T, c.K), generator=gen)
    ids[..., 1] = ids[..., 0]
    ids[..., 2] = (ids[..., 0] + c.G) % c.N
    valid = torch.rand(B, T, generator=gen) > 0.15
    valid[-1] = False
    valid[0, 64:128] = False
    bos = torch.zeros_like(valid)
    for i in (7, 31, 63, 64, 65, 127, 128):
        if i < T:
            bos[:, i] = True
            valid[1, i] = True
    # Row zero continues without a live reset through the empty middle chunk.
    bos[0] = ~valid[0]
    phase = torch.randint(-1024, 1024, (B, T), generator=gen) - 2**55
    phase[0] += 2**57
    if not packed:
        phase = phase[:, 0]
    pos = torch.tensor([2**57 + 3, 2**43 - 1, 2**61])
    bal = torch.randint(capacity + 1, (B, c.G), generator=gen, dtype=torch.int32)
    return ids, torch.rand(ids.shape, generator=gen), tables, valid, bos, bal, pos, phase


def cpu_chunk_transitions(inputs):
    """Build every chunk's transfer function independently, then compose and replay.

    Uses an add/subtract fractional clock and compares against the scalar
    oracle's independent arbitrary-precision floor-difference clock.
    """
    import numpy as np

    ids, _, tables, valid, bos, bal, pos, phase = inputs
    B, T, K = ids.shape
    c = tables.config
    p, q = c.clock.P, c.clock.Q
    offset = np.arange(c.G) * q // c.G
    mask = np.zeros((B, T, K), dtype=bool)
    counts = np.zeros((B, c.G), dtype=np.int64)
    end = bal.numpy().copy()
    positions = pos.tolist()
    groups = tables.expert_to_group.numpy()[ids.clamp(0, c.N - 1).numpy()]
    groups[(ids < 0).numpy() | (ids >= c.N).numpy()] = -1
    thresholds = tables.thresholds.tolist()
    initial = tables.initial.numpy()[:, None]
    for b in range(B):
        chunks = []
        n = positions[b]
        for start in range(0, T, 64):
            tokens = []
            remainder = n % q * p % q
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
                residue = residue + offset
                residue -= q * (residue >= q)
                ref = c.clock.base_refill + (residue >= q - p).astype(np.int32)
                tokens.append((t, reset, ref[:, None]))
            chunks.append(tokens)
        positions[b] = n

        def replay(tokens, state, emit):
            for t, reset, refill in tokens:
                state = np.minimum(c.B_max, (initial if reset else state) + refill)
                # A reset maps every incoming state onto a single column.
                seen = [0] * c.G
                for r, g in enumerate(groups[b, t]):
                    if g < 0:
                        continue
                    seen[g] += 1
                    take = (seen[g] <= (c.per_token_shard_cap or K)) & (state[g] >= thresholds[r])
                    state[g] -= take
                    if emit:
                        mask[b, t, r] = take[0]
                        counts[b, g] += int(take[0])
            return state

        states = np.broadcast_to(np.arange(c.B_max + 1), (c.G, c.B_max + 1))
        luts = [np.broadcast_to(replay(tokens, states, False), states.shape) for tokens in chunks]
        for tokens, lut in zip(chunks, luts, strict=True):
            entry = end[b].copy()
            end[b] = lut[np.arange(c.G), entry]
            np.testing.assert_array_equal(replay(tokens, entry[:, None], True)[:, 0], end[b])
    return torch.from_numpy(mask), torch.from_numpy(end), torch.tensor(positions), torch.from_numpy(counts)


BOUNDARIES = [
    (T, capacity, (None, 1, 2)[(ti + ci) % 3], (ti + ci) % 2 == 0)
    for ti, T in enumerate((1, 63, 64, 65, 128, 129, 256))
    for ci, capacity in enumerate((7, 32, 64, 127, 200))
]


@pytest.mark.parametrize("T,capacity,cap,renorm", BOUNDARIES)
def test_chunk_lut_composition_on_cpu(T, capacity, cap, renorm):
    inputs = boundary_case(T, capacity, cap, packed=renorm)
    expected = scalar_oracle(*inputs)
    mask, balance, pos, counts = cpu_chunk_transitions(inputs)
    for a, b in zip((mask, balance, pos, counts), (expected[0], *expected[2:]), strict=True):
        assert torch.equal(a, b)
    result = prefix_credit_admit_ref(*inputs, renormalize=renorm)
    weights = expected[1] if renorm else torch.where(mask, inputs[1], 0.0)
    for a, b in zip(result, (mask, weights, balance, pos, counts), strict=True):
        assert torch.equal(a, b)


@gpu
@pytest.mark.parametrize("T,capacity,cap,renorm", BOUNDARIES)
def test_native_boundary_matrix(T, capacity, cap, renorm):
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
    w64 = cpu[1].detach().double().requires_grad_()
    m = expected.admitted_mask
    w_m = torch.where(m, w64, 0.0)
    out64 = torch.where(m.any(-1, keepdim=True), w_m / w_m.sum(-1, keepdim=True).clamp_min(1e-9), 0.0) if renorm else w_m
    (out64 * coeff.double()).sum().backward()
    torch.testing.assert_close(args[1].grad.cpu(), w64.grad.float(), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("T,capacity", [(1, 64), (2048, 64), (129, 200)])
def test_sm100a_compile_without_device(T, capacity):
    """On a 4.9 Linux build host this compiles all launch specializations for B200."""
    import prefix_credit.kernels.cutedsl as native

    if native.cute is None:
        pytest.skip("requires the CuTeDSL compiler and CUDA driver bindings")
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    dsl = native.cutlass
    B, G, K, N = 4, 16, 8, 128
    C = (T + 63) // 64

    # Match PyTorch row-major storage, including a broadcast sequence phase.
    def tensor(dtype, *shape):
        strides = torch.empty(shape, device="meta").stride()
        return make_fake_tensor(dtype, tuple(shape), tuple(strides), assumed_align=16)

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
        make_fake_tensor(i64, (B, T), (1, 0)),
        tensor(u8, B, T, K),
        tensor(i32, B, G),
        tensor(i64, B),
        tensor(i64, B, G),
    )
    chunked = T > 1 and capacity <= 127
    scratch = ()
    if T > 1:
        scratch = (
            tensor(i32, B, T, K),
            tensor(i32, B, T),
            tensor(i32, B, C),
            tensor(i32, B, C),
        )
    if chunked:
        scratch += (
            tensor(u8, B, G, C, capacity + 1),
            tensor(u8, B, G, C),
            tensor(i32, B, G, C),
        )
    # A non-power-of-two period exercises both words of signed position/phase.
    cfg = (capacity, 2, 0, 5, 7)
    out = tensor(dsl.Float32, B, T, K)
    if T == 1:
        entry, args = native._launch_decode, (io, w, out, cfg, True)
    else:
        entry, args = native._launch_prefill, (io, w, out, scratch, cfg, chunked, True)
    native.cute.compile(entry, *args, make_fake_stream(), options="--gpu-arch sm_100a")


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


@gpu
@pytest.mark.parametrize("T,K,capacity", [(2113, 4, 64), (65, 33, 127), (1, 33, 200)])
def test_native_long_clock_and_multiple_rank_words(T, K, capacity):
    from benchmarks.benchmark_cutedsl import assert_result, copy_inputs

    c = PrefixCreditConfig(41, 7, K, 1.0, capacity, 2, per_token_shard_cap=2)
    table = CreditTables.build(c, "cpu", [(3 * i) % c.G for i in range(c.N)])
    ids = (torch.arange(T * K).reshape(1, T, K) * 11) % c.N
    valid = torch.ones(1, T, dtype=torch.bool)
    valid[:, 111::27] = False
    bos = torch.zeros_like(valid)
    bos[:, 2050::23] = True
    phase = torch.arange(T).reshape(1, T) - 2**61
    args = (
        ids,
        torch.ones_like(ids).float(),
        table,
        valid,
        bos,
        table.initial[None, :],
        torch.tensor([2**63 - 4]),
        phase,
    )
    expected = prefix_credit_admit_ref(*args)
    actual = prefix_credit_admit(*copy_inputs(args, "cuda"), backend="cutedsl")
    assert_result(actual, expected)
