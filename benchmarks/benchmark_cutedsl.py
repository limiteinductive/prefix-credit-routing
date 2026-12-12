#!/usr/bin/env python3
"""Benchmark and verify SM90 CuTeDSL prefix-credit prefill & decode kernels on one GPU."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prefix_credit.kernels.cutedsl import (  # noqa: E402
    CreditTables,
    PrefixCreditConfig,
    cutedsl_available,
    prefix_credit_admit_ref,
    prepare_cutedsl_launch,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prefill", "decode", "both"), default="both")
    for name, default in (
        ("B", 4),
        ("T", 256),
        ("G", 16),
        ("N", 128),
        ("K", 8),
        ("B-max", 32),
        ("warmup", 3),
        ("iters", 1),
    ):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument(
        "--compare-sequential",
        action="store_true",
        help="Also time and bit-check the sequential CuTeDSL scan against the parallel-chunked default",
    )
    args = parser.parse_args()
    if min(args.B, args.T, args.warmup, args.iters) < 1:
        parser.error("B, T, warmup and iters must be positive")
    if args.mode == "decode" and args.compare_sequential:
        parser.error("--compare-sequential applies to prefill mode only")
    if args.compare_sequential and args.T < 2:
        parser.error("--compare-sequential requires --T >= 2")
    if args.compare_sequential and args.B_max > 127:
        parser.error("--compare-sequential requires --B-max <= 127 (parallel-chunked LUT supports B_max <= 127)")
    return args


def input_tensors(args):
    ids, weights, tables, *state = args
    return (ids, weights, tables.expert_to_group, tables.initial, tables.thresholds, *state)


def copy_inputs(args, device):
    ids, weights, tables, *state = args

    def copy(x):
        return x.to(device=device, copy=True)

    tables = CreditTables(
        tables.config, copy(tables.expert_to_group), copy(tables.initial), copy(tables.thresholds)
    )
    return (copy(ids), copy(weights), tables, *(copy(x) for x in state))


def assert_result(actual, expected):
    for x, y in zip(actual, expected, strict=True):
        if x.is_floating_point():
            torch.testing.assert_close(x.cpu(), y.cpu(), rtol=2e-6, atol=1e-7)
        else:
            assert torch.equal(x.cpu(), y.cpu())


def poison(result):
    for x in result:
        if x.dtype == torch.bool:
            x.logical_not_()
        elif x.is_floating_point():
            x.fill_(float("nan"))
        else:
            x.fill_(-1)


def verify_replay(inputs, decode):
    """Rebind a cached specialization while both bindings are alive."""
    alternate = copy_inputs(inputs, inputs[0].device)
    ids, weights, tables, valid, bos, bal, pos, phase = alternate
    c = tables.config
    # Distinct values expose stale input pointers even if outputs rebind correctly.
    # Keep unique ranked experts in hot bursts and change their physical placement.
    ids.copy_((ids + 1) % c.N)
    weights.copy_(1.0 / (weights + 1))
    tables.expert_to_group.copy_(torch.roll((tables.expert_to_group + 1) % c.G, 1))
    tables.thresholds.fill_(c.B_max)
    tables.thresholds[0] = 1
    tables.initial.zero_()
    bal.zero_()
    pos.add_(2**40)
    phase.sub_(2**37)
    if not decode:
        valid[:, 13::29] = False
        bos[:, 31::127] = True
    # One full bucket guarantees an admitted control slot even for short decode.
    bal[0].fill_(c.B_max)
    bos[0, 0] = False

    def storage(x):
        return x.untyped_storage().data_ptr()

    original_ptrs = {storage(x) for x in input_tensors(inputs)}
    alt_ptrs = {storage(x) for x in input_tensors(alternate)}
    assert original_ptrs.isdisjoint(alt_ptrs)
    original_inputs = [x.clone() for x in input_tensors(inputs)]
    alt_inputs = [x.clone() for x in input_tensors(alternate)]
    launch, result = prepare_cutedsl_launch(*inputs, decode=decode)
    rebind, rebound = prepare_cutedsl_launch(*alternate, decode=decode)
    output_ptrs = [storage(x) for x in (*result, *rebound)]
    assert len(set(output_ptrs)) == len(output_ptrs)
    assert set(output_ptrs).isdisjoint(original_ptrs | alt_ptrs)

    launch()
    expected = [x.clone() for x in result]
    assert_result(result, prefix_credit_admit_ref(*copy_inputs(inputs, "cpu")))
    alternate_expected = prefix_credit_admit_ref(*copy_inputs(alternate, "cpu"))
    rebind()
    assert_result(rebound, alternate_expected)
    rebound_snapshot = [x.clone() for x in rebound]
    poison(result)
    launch()
    assert all(torch.equal(a, b) for a, b in zip(result, expected, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(rebound, rebound_snapshot, strict=True))
    poison(rebound)
    rebind()
    assert all(torch.equal(a, b) for a, b in zip(rebound, rebound_snapshot, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(result, expected, strict=True))
    for args, snapshot in ((inputs, original_inputs), (alternate, alt_inputs)):
        assert all(torch.equal(x, y) for x, y in zip(input_tensors(args), snapshot, strict=True))
    blocked = 1.0 - rebound.admitted_mask.sum().item() / (valid.sum().item() * c.K)
    if c.N >= c.K * c.G and c.K >= 3 and (ids.shape[1] >= 64 or ids.shape[0] >= 4):
        assert blocked > 0.30, f"Pointer-rebind stress case only blocked {blocked:.1%}"
    print(f"Distinct allocation replay matched CPU oracle, {blocked:.1%} of valid rebound slots blocked")
    return launch, result


def milliseconds(fn, iterations):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / iterations


def compare_sequential(args, launch, result, inputs):
    n = max(10, args.iters)
    native_ms = milliseconds(launch, n)
    sequential, seq_result = prepare_cutedsl_launch(*inputs, sequential=True)
    sequential()
    assert all(torch.equal(a, b) for a, b in zip(seq_result, result, strict=True))
    seq_ms = milliseconds(sequential, n)
    print(
        f"Parallel-chunked CuTeDSL {1000 * native_ms:.2f} us | "
        f"Sequential CuTeDSL {1000 * seq_ms:.2f} us ({seq_ms / native_ms:.2f}x speedup)"
    )


def prepare(args, mode):
    B, T, K = args.B, 1 if mode == "decode" else args.T, args.K
    c = PrefixCreditConfig(
        args.N,
        args.G,
        K,
        1.5,
        args.B_max,
        args.B_max / 2,
        rank_thresholds=tuple(1 if i < (K + 1) // 2 else max(1, args.B_max // 4) for i in range(K)),
    )
    device = torch.device("cuda", torch.cuda.current_device())
    tables = CreditTables.build(c, device)
    gen = torch.Generator(device=device).manual_seed(516)
    # Rotate the hot shard every 128 tokens. Within a burst all of its
    # experts outrank every cold expert, with random order and no duplicate IDs.
    hot = (torch.arange(B, device=device)[:, None] + torch.arange(T, device=device) // 128) % c.G
    scores = torch.rand((B, T, c.N), generator=gen, device=device)
    scores += (hot[..., None] == tables.expert_to_group).to(scores.dtype)
    weights, ids = scores.topk(K)
    valid = torch.ones((B, T), device=device, dtype=torch.bool)
    bos = torch.zeros_like(valid)
    phase = torch.arange(B, device=device)
    bal = tables.initial.expand(B, -1).clone()
    pos = torch.zeros_like(phase)
    if mode == "decode":
        pos = phase + 127
        bal.zero_()
    else:
        bos[:, 0] = True
    inputs = (ids, weights, tables, valid, bos, bal, pos, phase)
    launch, result = verify_replay(inputs, decode=mode == "decode")
    for _ in range(args.warmup):
        launch()
    torch.cuda.synchronize()
    if args.compare_sequential and mode == "prefill":
        compare_sequential(args, launch, result, inputs)
    else:
        timing = milliseconds(launch, max(10, args.iters))
        label = "sequential prefill" if (mode == "prefill" and args.B_max > 127) else mode
        print(f"Prepared {label} admission+combine {1000 * timing:.2f} us")
    return launch


@torch.no_grad()
def main():
    args = arguments()
    if not cutedsl_available():
        raise SystemExit("Requires Linux CUDA SM90+, cutlass.cute and CUDA driver bindings")
    modes = ("prefill", "decode") if args.mode == "both" else (args.mode,)
    launches = {mode: prepare(args, mode) for mode in modes}
    torch.cuda.synchronize()
    print(
        f"{torch.cuda.get_device_name()} sm{torch.cuda.get_device_capability()} | "
        f"replay check passed | {args.iters} Nsight-profiled iteration(s) per mode "
        f"(wall timing over {max(10, args.iters)} iters)",
        flush=True,
    )
    torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
    try:
        for mode, launch in launches.items():
            torch.cuda.nvtx.range_push("cutedsl_" + mode)
            try:
                for _ in range(args.iters):
                    launch()
                torch.cuda.synchronize()
            finally:
                torch.cuda.nvtx.range_pop()
    finally:
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())


if __name__ == "__main__":
    main()
