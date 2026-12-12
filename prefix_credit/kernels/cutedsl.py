"""Causal Prefix-Credit Routing: pure-PyTorch reference and SM90 CuTeDSL kernels.

Prefill runs as a parallel-chunked scan over ``PREFILL_CHUNK_SIZE``-token chunks:
1. ``_prefill_prepare_chunk`` resolves route groups, document summaries, and per-token clock entries.
2. ``_prefill_clock_starts`` scans chunk summaries into each chunk's starting clock residue and exit position.
3. ``_prefill_chunk_lut`` tabulates each chunk's exit balance for every entry balance in ``[0, B_max]`` (``B_max <= 127``).
4. ``_prefill_chunk_compose`` chains the chunk LUTs from ``bal_in`` (clamped on-device) to get each chunk's entry balance.
5. ``_prefill_chunk_emit`` replays every chunk in parallel to write admission masks and per-chunk admission counts.
6. ``_prefill_combine`` rescales admitted weights to preserve each token's proposed weight mass and reduces counts.

Single-step decode (``T == 1``, ``K <= 32``) fuses admission, state update, and mass-preserving weight rescaling into
one two-warp CTA per ``(sequence, 8-group tile)``. Layouts are marked dynamic along batch/sequence/chunk dimensions so
one prefill and one decode compilation cover all ``(B, T)`` shapes without per-length JIT misses.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
import math
from threading import Lock
from typing import NamedTuple, Optional

import torch
from torch import Tensor

from prefix_credit.clock import MAX_CLOCK_DENOM, RefillClock, initial_credits, rescale_admitted_weights

try:
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from cutlass.memory import SmemAllocator
except (ImportError, OSError):
    cute = None

PREFILL_CHUNK_SIZE = 64
LOG2_WARP_SIZE = 5
WARP_SIZE = 1 << LOG2_WARP_SIZE
DECODE_GROUPS_PER_TILE = 8
# Strictly below every absolute residue encoding (>= -MAX_CLOCK_DENOM), marking invalid tokens unambiguously.
INVALID_CLOCK = -(MAX_CLOCK_DENOM + 1)
MAX_CUTEDSL_CACHE_ENTRIES = 64


class ScanRule(NamedTuple):
    """Compile-time constants for the CuTeDSL admission scan."""

    b_max: int
    cap: int
    base_refill: int
    p: int
    q: int
    top_k: int
    num_groups: int


def cutedsl_available(device: torch.device | int | None = None) -> bool:
    """True when ``nvidia-cutlass-dsl`` is installed and the target CUDA device is NVIDIA SM90+."""
    if cute is None or not torch.cuda.is_available():
        return False
    if isinstance(device, torch.device) and device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device)[0] >= 9


@dataclass(frozen=True)
class PrefixCreditConfig:
    N: int
    G: int
    K: int
    c_shard: float
    B_max: int = 7
    B_0: float = 4
    rank_thresholds: Optional[tuple[int, ...]] = None
    per_token_shard_cap: Optional[int] = None

    def __post_init__(self) -> None:
        if any(type(n) is not int for n in (self.N, self.G, self.K, self.B_max)):
            raise ValueError("N, G, K and B_max must be integers")
        if not (0 < self.G <= self.N and 0 < self.K <= self.N):
            raise ValueError("Invalid shortlist or group size")
        if not (1 <= self.B_max <= 2**31 - 1 and 0 <= self.B_0 <= self.B_max):
            raise ValueError("Invalid initial balance or int32 capacity")
        if not (math.isfinite(self.c_shard) and 0 < self.c_shard * self.K <= self.G * self.B_max):
            raise ValueError("Invalid shard refill rate")
        if self.rank_thresholds is not None:
            if len(self.rank_thresholds) != self.K or any(
                type(v) is not int or not 1 <= v <= self.B_max for v in self.rank_thresholds
            ):
                raise ValueError("Expected K integer thresholds in [1, B_max]")
            if any(a > b for a, b in zip(self.rank_thresholds, self.rank_thresholds[1:])):
                raise ValueError("rank_thresholds must be nondecreasing")
        cap = self.per_token_shard_cap
        if cap is not None and (type(cap) is not int or cap < 1):
            raise ValueError("Invalid per-token shard cap")
        if self.B_max + self.clock.base_refill + 1 > 2**31 - 1:
            raise ValueError("B_max + max_refill must fit in signed int32")

    @cached_property
    def clock(self) -> RefillClock:
        return RefillClock.from_shard_rate(self.G, self.K, self.c_shard)


@dataclass(frozen=True)
class CreditTables:
    config: PrefixCreditConfig
    expert_to_group: Tensor
    initial: Tensor
    thresholds: Tensor

    @classmethod
    def build(cls, config: PrefixCreditConfig, device: torch.device | str, expert_to_group=None) -> CreditTables:
        """Materialize immutable layer constants once, validating expert-to-group placement at setup."""
        c = config
        if expert_to_group is None:
            mapping = torch.arange(c.N, device=device, dtype=torch.int64) * c.G // c.N
        else:
            mapping = torch.as_tensor(expert_to_group)
            if mapping.shape != (c.N,) or mapping.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected integer expert_to_group[N]")
            if bool(((mapping < 0) | (mapping >= c.G)).any()):
                raise ValueError("Invalid group ID")
        return cls(
            c,
            mapping.to(device=device, dtype=torch.int32, copy=True),
            initial_credits(c.G, c.B_max, c.B_0, device).int(),
            torch.tensor(c.rank_thresholds or (1,) * c.K, device=device, dtype=torch.int32),
        )


class CreditResult(NamedTuple):
    admitted_mask: Tensor  # [B, T, K] bool
    weights: Tensor  # [B, T, K] mass-preserving rescaled weights
    bal_out: Tensor  # [B, G] int32
    t_doc_out: Tensor  # [B] int64
    group_counts: Tensor  # [B, G] int64


def _check(ids, weights, tables, valid, bos, bal, pos, phase, logits=None) -> None:
    if ids.ndim != 3 or ids.shape[-1] != tables.config.K or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected int32/int64 ranked expert IDs [B,T,K]")
    B, T, _ = ids.shape
    if weights.shape != ids.shape or weights.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Expected fp16, bf16 or fp32 weights matching the shortlist")
    if logits is not None and (logits.shape != ids.shape or logits.device != ids.device or not logits.is_floating_point()):
        raise ValueError("Expected floating-point logits matching ids shape and device")
    for tensor, shape, dtype in (
        (valid, (B, T), torch.bool),
        (bos, (B, T), torch.bool),
        (bal, (B, tables.config.G), torch.int32),
        (pos, (B,), torch.int64),
    ):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Expected {shape} {dtype}, got {tensor.shape} {tensor.dtype}")
    if phase.shape not in ((B,), (B, T)) or phase.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer seq_phase[B] or packed seq_phase[B,T]")
    if any(
        x.device != ids.device
        for x in (
            weights,
            valid,
            bos,
            bal,
            pos,
            phase,
            tables.initial,
            tables.expert_to_group,
            tables.thresholds,
        )
    ):
        raise ValueError("All route inputs and tables must share one device")


def prefix_credit_admit_ref(
    ids: Tensor,
    weights: Tensor,
    tables: CreditTables,
    is_valid: Tensor,
    is_bos: Tensor,
    bal_in: Tensor,
    t_doc_in: Tensor,
    seq_phase: Tensor,
    *,
    renormalize: bool = True,
    logits: Tensor | None = None,
) -> CreditResult:
    """Pure-PyTorch sequential oracle. Padding preserves state; out-of-range route slots are ignored."""
    _check(ids, weights, tables, is_valid, is_bos, bal_in, t_doc_in, seq_phase, logits=logits)
    c = tables.config
    B, T, K = ids.shape
    cap = c.per_token_shard_cap or K
    bal = bal_in.to(torch.int64).clamp(0, c.B_max)
    pos = t_doc_in.to(torch.int64).clone()
    counts = torch.zeros((B, c.G), dtype=torch.int64, device=ids.device)
    mask = torch.zeros((B, T, K), dtype=torch.bool, device=ids.device)
    present = (ids >= 0) & (ids < c.N)
    groups = tables.expert_to_group[ids.long().clamp(0, c.N - 1)].long()
    init64 = tables.initial.to(torch.int64).unsqueeze(0)
    thr64 = tables.thresholds.to(torch.int64)

    for t in range(T):
        valid = is_valid[:, t]
        reset = valid & is_bos[:, t]
        pos = torch.where(reset, torch.ones_like(pos), pos + valid.to(torch.int64))
        phase_t = seq_phase if seq_phase.ndim == 1 else seq_phase[:, t]
        refill = c.clock.refill(pos, phase_t)
        base_bal = torch.where(reset.unsqueeze(-1), init64, bal)
        bal = torch.where(valid.unsqueeze(-1), (base_bal + refill).clamp_max(c.B_max), bal)
        admitted_on_g = torch.zeros_like(bal)
        for r in range(K):
            group = groups[:, t, r : r + 1]
            cand = (valid & present[:, t, r]).unsqueeze(-1)
            under_cap = admitted_on_g.gather(1, group) < cap
            admit = cand & (bal.gather(1, group) >= thr64[r]) & under_cap
            admitted_on_g.scatter_add_(1, group, admit.to(torch.int64))
            bal.scatter_add_(1, group, -admit.to(torch.int64))
            counts.scatter_add_(1, group, admit.to(torch.int64))
            mask[:, t, r] = admit[:, 0]

    out_weights = rescale_admitted_weights(weights, mask, preserve_mass=renormalize, logits=logits)
    return CreditResult(mask, out_weights, bal.to(torch.int32), pos, counts)


def prefix_credit_decode_step_ref(ids: Tensor, *args, **kwargs) -> CreditResult:
    if ids.ndim != 3 or ids.shape[1] != 1:
        raise ValueError("prefix_credit_decode_step_ref requires ids of shape [B, 1, K]")
    return prefix_credit_admit_ref(ids, *args, **kwargs)


_CUTEDSL_CACHE: OrderedDict[tuple, object] = OrderedDict()
_CUTEDSL_LOCK = Lock()

if cute is not None:

    @cute.jit
    def _mod32(x, q: cutlass.Constexpr):
        """``x mod q`` for a 32-bit ``x`` read as unsigned."""
        return cutlass.Int32(cutlass.Uint32(x) % cutlass.Uint32(q))

    @cute.jit
    def _signed_residue(x, q: cutlass.Constexpr):
        """``x mod q`` in ``[0, q)`` for any signed 64-bit ``x``, from two 32-bit unsigned remainders."""
        rem = cutlass.Int32(0)
        if cutlass.const_expr((q & (q - 1)) == 0):
            rem = cutlass.Int32(x) & (q - 1)
        else:
            wide = cutlass.Int64(x)
            hi = _mod32(wide >> 32, q)
            lo = _mod32(wide, q)
            correction = cutlass.Int32(wide < 0) * ((1 << 64) % q)
            rem = _mod32(hi * ((1 << 32) % q) + lo + q - correction, q)
        return rem

    @cute.jit
    def _wrap(x, q: cutlass.Constexpr):
        """``x mod q`` for ``x`` in ``[0, 2q)``."""
        return cutlass.select_(x >= q, x - q, x)

    @cute.jit
    def _group_phase(g, q: cutlass.Constexpr, groups: cutlass.Constexpr):
        """Group ``g``'s clock offset ``g * q // groups``, matching ``RefillClock.phases``."""
        if cutlass.const_expr(groups * q <= 2**32):
            offset = cutlass.Uint32(g) * cutlass.Uint32(q) // cutlass.Uint32(groups)
        else:
            offset = cutlass.Uint64(g) * cutlass.Uint64(q) // cutlass.Uint64(groups)
        return cutlass.Int32(offset)

    @cute.jit
    def _owner(ids, mapping, b, t, r):
        """Expert group of route ``r`` of token ``(b, t)``, or -1 for a dropped or out-of-range expert."""
        eid = ids[b, t, r]
        group = cutlass.Int32(-1)
        if (eid >= 0) & (eid < mapping.shape[0]):
            group = mapping[eid]
        return group

    # Document-position monoid packed in one Int32 for single-shuffle warp scans:
    #   s >= 0: "advance by s" (s live tokens, no BOS)
    #   s < 0:  "reset to n" with n = -s - 1 (BOS followed by n live tokens counting the BOS)
    @cute.jit
    def _encode_reset(n):
        return -n - 1

    @cute.jit
    def _decode_reset(s):
        return -s - 1

    @cute.jit
    def _is_reset(s):
        return s < 0

    @cute.jit
    def _combine_doc_summary(left, right):
        advanced = cutlass.select_(_is_reset(left), _encode_reset(_decode_reset(left) + right), left + right)
        return cutlass.select_(_is_reset(right), right, advanced)

    @cute.jit
    def _advance_position(pos, summary):
        return cutlass.select_(_is_reset(summary), cutlass.Int64(_decode_reset(summary)), pos + cutlass.Int64(summary))

    @cute.jit
    def _warp_prefix(summary, lane):
        for i in cutlass.range_constexpr(LOG2_WARP_SIZE):
            prev = cute.arch.shuffle_sync_up(summary, 1 << i)
            if lane >= 1 << i:
                summary = _combine_doc_summary(prev, summary)
        return summary

    # clock[b, t] holds a token's clock residue (doc_pos * P + seq_phase) mod Q:
    #   INVALID_CLOCK           invalid token (state unchanged)
    #   r >= 0                  relative to chunk start (add chunk_start_residue mod Q)
    #   _encode_abs_residue(r)  absolute (< 0): a BOS earlier in this chunk fixed doc_pos
    @cute.jit
    def _encode_abs_residue(r):
        return -r - 1

    @cute.jit
    def _decode_abs_residue(entry):
        return -entry - 1

    @cute.jit
    def _clock_entry(summary, phase, p: cutlass.Constexpr, q: cutlass.Constexpr):
        absolute = _is_reset(summary)
        offset = cutlass.select_(absolute, _decode_reset(summary), summary)
        residue = _mod32(_mod32(offset, q) * p + _signed_residue(phase, q), q)
        return cutlass.select_(absolute, _encode_abs_residue(residue), residue)

    @cute.jit
    def _token_residue(entry, chunk_start_residue, q: cutlass.Constexpr):
        return cutlass.select_(entry < 0, _decode_abs_residue(entry), _wrap(chunk_start_residue + entry, q))

    @cute.jit
    def _token_refill(residue, group_phase, rule: cutlass.Constexpr):
        return rule.base_refill + cutlass.Int32(_wrap(residue + group_phase, rule.q) >= rule.q - rule.p)

    @cute.jit
    def _credit(balance, refill, reset, b0, b_max: cutlass.Constexpr):
        return cutlass.min(cutlass.select_(reset, b0, balance) + refill, b_max)

    @cute.jit
    def _scan_chunk(b, g, c, balance, chunk_inputs, rule: cutlass.Constexpr, mask=None):
        """Runs group ``g``'s balance through chunk ``c`` of row ``b``; with ``mask``, writes admissions."""
        groups, clock, bos, b0, table, chunk_start_residue = chunk_inputs
        group_phase = _group_phase(g, rule.q, rule.num_groups)
        start_residue = chunk_start_residue[b, c]
        admitted = cutlass.Int32(0)
        t0 = c * PREFILL_CHUNK_SIZE
        for t in range(t0, cutlass.min(t0 + PREFILL_CHUNK_SIZE, clock.shape[1])):
            entry = clock[b, t]
            if entry != INVALID_CLOCK:
                refill = _token_refill(_token_residue(entry, start_residue, rule.q), group_phase, rule)
                balance = _credit(balance, refill, bos[b, t] != 0, b0[g], rule.b_max)
                admitted_on_g = cutlass.Int32(0)
                for r in cutlass.range_constexpr(rule.top_k):
                    present = groups[b, t, r] == g
                    take = present & (admitted_on_g < rule.cap) & (balance >= table[r])
                    admitted_on_g = admitted_on_g + cutlass.Int32(take)
                    balance = balance - cutlass.Int32(take)
                    if cutlass.const_expr(mask is not None):
                        if present:
                            mask[b, t, r] = cutlass.Uint8(take)
                admitted = admitted + admitted_on_g
        return balance, admitted

    @cute.kernel
    def _prefill_prepare_chunk(ids, valid, bos, mapping, phase, groups, clock, summaries, mask, rule: cutlass.Constexpr):
        """One warp per (row b, chunk c): resolves route groups, clock entries, and chunk summary."""
        b, c, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        carried = cutlass.Int32(0)
        for half in cutlass.range_constexpr(PREFILL_CHUNK_SIZE // WARP_SIZE):
            t = c * PREFILL_CHUNK_SIZE + half * WARP_SIZE + lane
            live = cutlass.Boolean(False)
            reset = cutlass.Boolean(False)
            if t < ids.shape[1]:
                live = valid[b, t] != 0
                reset = live & (bos[b, t] != 0)
            token = cutlass.select_(reset, _encode_reset(1), cutlass.Int32(live))
            summary = _combine_doc_summary(carried, _warp_prefix(token, lane))
            if t < ids.shape[1]:
                if live:
                    phase_val = phase[b, 0] if phase.shape[1] == 1 else phase[b, t]
                    clock[b, t] = _clock_entry(summary, phase_val, rule.p, rule.q)
                else:
                    clock[b, t] = INVALID_CLOCK
                for r in cutlass.range_constexpr(rule.top_k):
                    groups[b, t, r] = _owner(ids, mapping, b, t, r)
                    mask[b, t, r] = cutlass.Uint8(0)
            carried = cute.arch.shuffle_sync(summary, WARP_SIZE - 1)
        if lane == 0:
            summaries[b, c] = carried

    @cute.kernel
    def _prefill_clock_starts(summaries, pos_in, chunk_start_residue, pos_out, rule: cutlass.Constexpr):
        """One warp per row b scans chunk summaries into every chunk's starting residue and final position."""
        b, _, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        chunks = summaries.shape[1]
        pos = pos_in[b]
        for tile in cutlass.range((chunks + WARP_SIZE - 1) // WARP_SIZE, unroll=1):
            c = tile * WARP_SIZE + lane
            s = summaries[b, c] if c < chunks else cutlass.Int32(0)
            inclusive = _warp_prefix(s, lane)
            exclusive = cute.arch.shuffle_sync_up(inclusive, 1)
            if lane == 0:
                exclusive = cutlass.Int32(0)
            if c < chunks:
                position = _advance_position(pos, exclusive)
                chunk_start_residue[b, c] = _mod32(_signed_residue(position, rule.q) * rule.p, rule.q)
            pos = _advance_position(pos, cute.arch.shuffle_sync(inclusive, WARP_SIZE - 1))
        if lane == 0:
            pos_out[b] = pos

    @cute.jit
    def _load_thresholds(table, top_k: cutlass.Constexpr):
        reg = cute.make_rmem_tensor((top_k,), cutlass.Int32)
        for r in cutlass.range_constexpr(top_k):
            reg[r] = table[r]
        return reg

    @cute.jit
    def _stage_chunk(chunk_inputs, refills, resets, eligible, b, g, c, tid, threads: cutlass.Constexpr, rule: cutlass.Constexpr):
        """Cooperatively stages a 64-token chunk's refills, BOS flags, and per-token eligible route bitmasks in SMEM."""
        groups, clock, bos, _, _, chunk_start_residue = chunk_inputs
        group_phase = _group_phase(g, rule.q, rule.num_groups)
        start_residue = chunk_start_residue[b, c]
        words = (rule.top_k + WARP_SIZE - 1) // WARP_SIZE
        for stripe in cutlass.range_constexpr((PREFILL_CHUNK_SIZE + threads - 1) // threads):
            i = stripe * threads + tid
            if i < PREFILL_CHUNK_SIZE:
                t = c * PREFILL_CHUNK_SIZE + i
                entry = INVALID_CLOCK
                if t < clock.shape[1]:
                    entry = clock[b, t]
                live = entry != INVALID_CLOCK
                if live:
                    refills[i] = _token_refill(_token_residue(entry, start_residue, rule.q), group_phase, rule)
                    resets[i] = cutlass.Uint8(bos[b, t] != 0)
                else:
                    refills[i] = cutlass.Int32(0)
                    resets[i] = cutlass.Uint8(0)
                seen_on_g = cutlass.Int32(0)
                for word in cutlass.range_constexpr(words):
                    bits = cutlass.Uint32(0)
                    if live:
                        for j in cutlass.range_constexpr(min(WARP_SIZE, rule.top_k - word * WARP_SIZE)):
                            match = groups[b, t, word * WARP_SIZE + j] == g
                            bits = bits | (cutlass.Uint32(match & (seen_on_g < rule.cap)) << j)
                            seen_on_g = seen_on_g + cutlass.Int32(match)
                    eligible[i, word] = bits
        cute.arch.sync_threads()

    @cute.jit
    def _spend_token(balance, eligible, i, thresholds, top_k: cutlass.Constexpr):
        words = (top_k + WARP_SIZE - 1) // WARP_SIZE
        for word in cutlass.range_constexpr(words):
            bits = eligible[i, word]
            if bits != 0:
                for j in cutlass.range_constexpr(min(WARP_SIZE, top_k - word * WARP_SIZE)):
                    take = ((bits & (1 << j)) != 0) & (balance >= thresholds[word * WARP_SIZE + j])
                    balance = balance - cutlass.Int32(take)
        return balance

    @cute.kernel
    def _prefill_chunk_lut(chunk_inputs, lut, rule: cutlass.Constexpr, threads: cutlass.Constexpr):
        """Thread ``s`` of CTA (b, g, c), one per starting balance, tabulates chunk c's exit balance from SMEM."""
        b, g, c = cute.arch.block_idx()
        start, _, _ = cute.arch.thread_idx()
        _, _, _, b0, table, _ = chunk_inputs
        words = (rule.top_k + WARP_SIZE - 1) // WARP_SIZE
        smem = SmemAllocator()
        refills = smem.allocate_tensor(cutlass.Int32, cute.make_layout(PREFILL_CHUNK_SIZE))
        resets = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(PREFILL_CHUNK_SIZE))
        eligible = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((PREFILL_CHUNK_SIZE, words)))
        _stage_chunk(chunk_inputs, refills, resets, eligible, b, g, c, start, threads, rule)
        if start <= rule.b_max:
            thresholds = _load_thresholds(table, rule.top_k)
            init_bal = b0[g]
            balance = cutlass.Int32(start)
            for i in cutlass.range(PREFILL_CHUNK_SIZE, unroll=1):
                balance = _credit(balance, refills[i], resets[i] != 0, init_bal, rule.b_max)
                balance = _spend_token(balance, eligible, i, thresholds, rule.top_k)
            lut[b, g, c, start] = cutlass.Uint8(balance)

    @cute.kernel
    def _prefill_chunk_compose(bal_in, lut, chunk_start_balance, bal_out, rule: cutlass.Constexpr):
        """Scalar CTA per (b, g): chains chunk LUTs from ``bal_in``, recording every chunk's entry balance."""
        b, g, _ = cute.arch.block_idx()
        balance = cutlass.min(cutlass.max(bal_in[b, g], 0), rule.b_max)
        for c in range(lut.shape[2]):
            chunk_start_balance[b, g, c] = cutlass.Uint8(balance)
            balance = cutlass.Int32(lut[b, g, c, balance])
        bal_out[b, g] = balance

    @cute.kernel
    def _prefill_chunk_emit(chunk_inputs, chunk_start_balance, mask, chunk_counts, rule: cutlass.Constexpr):
        """64-thread CTA per (b, g, c): stages chunk in SMEM, computes token entry balances, emits masks in parallel."""
        b, g, c = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        groups, _, _, b0, table, _ = chunk_inputs
        words = (rule.top_k + WARP_SIZE - 1) // WARP_SIZE
        smem = SmemAllocator()
        refills = smem.allocate_tensor(cutlass.Int32, cute.make_layout(PREFILL_CHUNK_SIZE))
        resets = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(PREFILL_CHUNK_SIZE))
        eligible = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((PREFILL_CHUNK_SIZE, words)))
        available = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(PREFILL_CHUNK_SIZE))
        _stage_chunk(chunk_inputs, refills, resets, eligible, b, g, c, tid, PREFILL_CHUNK_SIZE, rule)
        thresholds = _load_thresholds(table, rule.top_k)
        if tid == 0:
            init_bal = b0[g]
            balance = cutlass.Int32(chunk_start_balance[b, g, c])
            admitted = cutlass.Int32(0)
            for i in cutlass.range(PREFILL_CHUNK_SIZE, unroll=1):
                credited = _credit(balance, refills[i], resets[i] != 0, init_bal, rule.b_max)
                available[i] = cutlass.Uint8(credited)
                balance = _spend_token(credited, eligible, i, thresholds, rule.top_k)
                admitted = admitted + (credited - balance)
            chunk_counts[b, g, c] = admitted
        cute.arch.sync_threads()
        t = c * PREFILL_CHUNK_SIZE + tid
        if t < groups.shape[1]:
            balance = cutlass.Int32(available[tid])
            for r in cutlass.range_constexpr(rule.top_k):
                if groups[b, t, r] == g:
                    bits = eligible[tid, r // WARP_SIZE]
                    take = ((bits & (1 << (r % WARP_SIZE))) != 0) & (balance >= thresholds[r])
                    mask[b, t, r] = cutlass.Uint8(take)
                    balance = balance - cutlass.Int32(take)

    @cute.kernel
    def _prefill_sequential_scan(chunk_inputs, bal_in, mask, bal_out, counts, rule: cutlass.Constexpr):
        """Scalar CTA per (b, g): sequential fallback for ``B_max > 127`` and benchmark control."""
        b, g, _ = cute.arch.block_idx()
        _, _, _, _, _, chunk_start_residue = chunk_inputs
        balance = cutlass.min(cutlass.max(bal_in[b, g], 0), rule.b_max)
        total = cutlass.Int64(0)
        for c in range(chunk_start_residue.shape[1]):
            balance, admitted = _scan_chunk(b, g, c, balance, chunk_inputs, rule, mask=mask)
            total = total + cutlass.Int64(admitted)
        bal_out[b, g] = balance
        counts[b, g] = total

    @cute.kernel
    def _prefill_combine(
        weights,
        mask,
        out,
        counts,
        chunk_counts,
        rule: cutlass.Constexpr,
        chunked: cutlass.Constexpr,
        renorm: cutlass.Constexpr,
    ):
        """Rescales admitted weights to preserve proposed mass (Algorithm 1) and reduces chunk counts."""
        b, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        t = tile * 128 + tid
        if t < weights.shape[1]:
            orig_mass = cutlass.Float32(0.0)
            max_admitted = cutlass.Float32(0.0)
            for r in cutlass.range_constexpr(rule.top_k):
                w_raw = cutlass.Float32(weights[b, t, r])
                orig_mass = orig_mass + w_raw
                if mask[b, t, r] != 0:
                    max_admitted = cutlass.max(max_admitted, w_raw)
            scaled_sum = cutlass.Float32(0.0)
            if cutlass.const_expr(renorm):
                if max_admitted > 0.0:
                    for r in cutlass.range_constexpr(rule.top_k):
                        if mask[b, t, r] != 0:
                            scaled_sum = scaled_sum + cutlass.Float32(weights[b, t, r]) / max_admitted
            for r in cutlass.range_constexpr(rule.top_k):
                admitted = mask[b, t, r] != 0
                w_out = cutlass.Float32(0.0)
                if admitted:
                    w_raw = cutlass.Float32(weights[b, t, r])
                    if cutlass.const_expr(renorm):
                        if max_admitted > 0.0:
                            w_out = ((w_raw / max_admitted) / scaled_sum) * orig_mass
                    else:
                        w_out = w_raw
                out[b, t, r] = out.element_type(w_out)
        if cutlass.const_expr(chunked):
            g = tile * 4 + (tid >> LOG2_WARP_SIZE)
            lane = tid & (WARP_SIZE - 1)
            if g < rule.num_groups:
                chunks = chunk_counts.shape[2]
                total = cutlass.Int64(0)
                for stripe in cutlass.range((chunks + WARP_SIZE - 1) // WARP_SIZE, unroll=1):
                    c = stripe * WARP_SIZE + lane
                    if c < chunks:
                        total = total + cutlass.Int64(chunk_counts[b, g, c])
                for i in cutlass.range_constexpr(LOG2_WARP_SIZE):
                    total = total + cute.arch.shuffle_sync_bfly(total, 1 << i)
                if lane == 0:
                    counts[b, g] = total

    @cute.kernel
    def _decode_scan(io, weights, out, rule: cutlass.Constexpr, renorm: cutlass.Constexpr):
        """One decode token per row b; CTA (b, tile) runs two warps over the token's K routes:
        warp 0 (group state): lane i owns group ``tile * DECODE_GROUPS_PER_TILE + i``;
        warp 1 (candidate masks & mass-preserving weights, tile 0 only): lane r owns route r."""
        ids, valid, bos, mapping, b0, table, bal_in, pos_in, phase, mask, bal_out, pos_out, counts = io
        b, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // WARP_SIZE
        lane = tid % WARP_SIZE
        num_groups = rule.num_groups
        if (warp == 0) | (tile == 0):
            owner = cutlass.Int32(-1)
            threshold = cutlass.Int32(1)
            if lane < rule.top_k:
                owner = _owner(ids, mapping, b, 0, lane)
                threshold = table[lane]
            g = cutlass.select_(warp == 0, tile * DECODE_GROUPS_PER_TILE + lane, owner)
            safe_g = cutlass.min(cutlass.max(g, 0), num_groups - 1)
            live = valid[b, 0] != 0
            reset = live & (bos[b, 0] != 0)
            pos = cutlass.select_(reset, cutlass.Int64(1), pos_in[b] + cutlass.Int64(live))
            q = rule.q
            residue = _mod32(_signed_residue(pos, q) * rule.p + _signed_residue(phase[b, 0], q), q)
            refill = _token_refill(residue, _group_phase(safe_g, q, num_groups), rule)
            clamped_bal = cutlass.min(cutlass.max(bal_in[b, safe_g], 0), rule.b_max)
            credited = _credit(clamped_bal, refill, reset, b0[safe_g], rule.b_max)
            balance = cutlass.select_(live, credited, clamped_bal)
            admitted_on_g = cutlass.Int32(0)
            lane_route_admitted = cutlass.Boolean(False)
            for r in cutlass.range_constexpr(rule.top_k):
                route_group = cute.arch.shuffle_sync(owner, r)
                route_threshold = cute.arch.shuffle_sync(threshold, r)
                present = live & (route_group == g) & (g >= 0)
                take = present & (admitted_on_g < rule.cap) & (balance >= route_threshold)
                admitted_on_g = admitted_on_g + cutlass.Int32(take)
                balance = balance - cutlass.Int32(take)
                if (warp == 1) & (lane == r):
                    lane_route_admitted = take
            if (warp == 0) & (lane < DECODE_GROUPS_PER_TILE) & (g < num_groups):
                bal_out[b, g] = balance
                counts[b, g] = cutlass.Int64(admitted_on_g)
            if (tile == 0) & (tid == 0):
                pos_out[b] = pos
            if warp == 1:
                w_raw = cutlass.Float32(0.0)
                if lane < rule.top_k:
                    w_raw = cutlass.Float32(weights[b, 0, lane])
                w_admitted = cutlass.select_(lane_route_admitted, w_raw, cutlass.Float32(0.0))
                w_out = w_admitted
                if cutlass.const_expr(renorm):
                    orig_mass = cutlass.Float32(0.0)
                    max_admitted = cutlass.Float32(0.0)
                    for r in cutlass.range_constexpr(rule.top_k):
                        orig_mass = orig_mass + cute.arch.shuffle_sync(w_raw, r)
                        max_admitted = cutlass.max(max_admitted, cute.arch.shuffle_sync(w_admitted, r))
                    w_scaled = cutlass.select_(max_admitted > 0.0, w_admitted / max_admitted, cutlass.Float32(0.0))
                    scaled_sum = cutlass.Float32(0.0)
                    for r in cutlass.range_constexpr(rule.top_k):
                        scaled_sum = scaled_sum + cute.arch.shuffle_sync(w_scaled, r)
                    w_out = cutlass.select_(
                        lane_route_admitted & (max_admitted > 0.0),
                        (w_scaled / scaled_sum) * orig_mass,
                        cutlass.Float32(0.0),
                    )
                if lane < rule.top_k:
                    mask[b, 0, lane] = cutlass.Uint8(lane_route_admitted)
                    out[b, 0, lane] = out.element_type(w_out)

    @cute.jit
    def _launch_decode(
        io, weights, out, rule: cutlass.Constexpr, renorm: cutlass.Constexpr, stream: cuda_driver.CUstream
    ):
        ids = io[0]
        tiles = (rule.num_groups + DECODE_GROUPS_PER_TILE - 1) // DECODE_GROUPS_PER_TILE
        _decode_scan(io, weights, out, rule, renorm).launch(
            grid=(ids.shape[0], tiles, 1), block=(2 * WARP_SIZE, 1, 1), stream=stream
        )

    @cute.jit
    def _launch_prefill(
        io,
        weights,
        out,
        scratch,
        rule: cutlass.Constexpr,
        chunked: cutlass.Constexpr,
        renorm: cutlass.Constexpr,
        stream: cuda_driver.CUstream,
    ):
        ids, valid, bos, mapping, b0, table, bal_in, pos_in, phase, mask, bal_out, pos_out, counts = io
        groups, clock, summaries, chunk_start_residue = scratch[:4]
        chunk_inputs = (groups, clock, bos, b0, table, chunk_start_residue)
        B = ids.shape[0]
        T = ids.shape[1]
        G = rule.num_groups
        C = summaries.shape[1]
        warp, scalar = (WARP_SIZE, 1, 1), (1, 1, 1)
        _prefill_prepare_chunk(ids, valid, bos, mapping, phase, groups, clock, summaries, mask, rule).launch(
            grid=(B, C, 1), block=warp, stream=stream
        )
        _prefill_clock_starts(summaries, pos_in, chunk_start_residue, pos_out, rule).launch(
            grid=(B, 1, 1), block=warp, stream=stream
        )
        tiles = (T + 127) // 128
        chunk_counts = counts
        if cutlass.const_expr(chunked):
            lut, chunk_start_balance, chunk_counts = scratch[4:]
            lut_threads = ((rule.b_max + WARP_SIZE) // WARP_SIZE) * WARP_SIZE
            _prefill_chunk_lut(chunk_inputs, lut, rule, lut_threads).launch(
                grid=(B, G, C), block=(lut_threads, 1, 1), stream=stream
            )
            _prefill_chunk_compose(bal_in, lut, chunk_start_balance, bal_out, rule).launch(
                grid=(B, G, 1), block=scalar, stream=stream
            )
            _prefill_chunk_emit(chunk_inputs, chunk_start_balance, mask, chunk_counts, rule).launch(
                grid=(B, G, C), block=(PREFILL_CHUNK_SIZE, 1, 1), stream=stream
            )
            tiles = cutlass.max(tiles, (G + 3) // 4)
        else:
            _prefill_sequential_scan(chunk_inputs, bal_in, mask, bal_out, counts, rule).launch(
                grid=(B, G, 1), block=scalar, stream=stream
            )
        _prefill_combine(weights, mask, out, counts, chunk_counts, rule, chunked, renorm).launch(
            grid=(B, tiles, 1), block=(128, 1, 1), stream=stream
        )


@dataclass
class _PreparedLaunch:
    program: object
    arguments: list
    owners: tuple
    result: CreditResult
    device: torch.device

    def __call__(self) -> CreditResult:
        with torch.cuda.device(self.device):
            self.program.run_compiled_program(self.arguments)
        return self.result


def _unit_inner_stride(x: Tensor) -> Tensor:
    """Ensures ``x.stride(-1) == 1`` (even for size-1 dims where ``.contiguous()`` is a no-op)."""
    if x.stride(-1) == 1:
        return x
    return torch.empty(x.shape, dtype=x.dtype, device=x.device).copy_(x)


def prepare_cutedsl_launch(
    ids: Tensor,
    weights: Tensor,
    tables: CreditTables,
    is_valid: Tensor,
    is_bos: Tensor,
    bal_in: Tensor,
    t_doc_in: Tensor,
    seq_phase: Tensor,
    *,
    decode: bool = False,
    renormalize: bool = True,
    sequential: bool = False,
):
    """Bind fixed pointers on the current CUDA stream for zero-overhead repeated inference/profiling.

    Returns ``(launch, result)``. Each ``launch()`` overwrites ``result`` in place. Use
    ``prefix_credit_admit`` for differentiable weights or ``logits``-space softmax normalization.
    """
    _check(ids, weights, tables, is_valid, is_bos, bal_in, t_doc_in, seq_phase)
    B, T, K = ids.shape
    if decode and T != 1:
        raise ValueError("decode requires ids of shape [B, 1, K]")
    if not B or not T:
        raise ValueError("Prepared launch requires nonempty grid")
    if not (ids.is_cuda and cutedsl_available(ids.device)):
        raise RuntimeError("CuTeDSL requires an NVIDIA SM90+ CUDA device with nvidia-cutlass-dsl installed")
    c = tables.config
    if not (1 <= c.clock.Q <= MAX_CLOCK_DENOM and 0 <= c.clock.P < c.clock.Q):
        raise ValueError(f"Clock P/Q = {c.clock.P}/{c.clock.Q} requires 0 <= P < Q <= {MAX_CLOCK_DENOM}")

    rule = ScanRule(c.B_max, min(K, c.per_token_shard_cap or K), c.clock.base_refill, c.clock.P, c.clock.Q, K, c.G)
    result = CreditResult(
        torch.zeros(ids.shape, dtype=torch.bool, device=ids.device),
        torch.empty(weights.shape, dtype=weights.dtype, device=weights.device),
        torch.empty(bal_in.shape, dtype=bal_in.dtype, device=bal_in.device),
        torch.empty(t_doc_in.shape, dtype=t_doc_in.dtype, device=t_doc_in.device),
        torch.empty(bal_in.shape, dtype=torch.int64, device=bal_in.device),
    )
    # Keep 1-D seq_phase[B] live-aliased as [B, 1] (stride (1, 1), zero copy) so in-place updates stay visible on replay.
    phase = seq_phase[:, None] if seq_phase.ndim == 1 else seq_phase
    raw_inputs = (ids, weights, tables.expert_to_group, tables.initial, tables.thresholds, is_valid, is_bos, bal_in, t_doc_in, phase)
    if any(x.stride(-1) != 1 for x in raw_inputs):
        raise ValueError(
            "prepare_cutedsl_launch binds live tensor pointers and requires stride(-1) == 1 on all inputs "
            "(call prefix_credit_admit for automatic normalization of non-unit inner strides)."
        )
    # uint8 avoids relying on DLPack's representation of torch.bool.
    io = (
        ids,
        is_valid.view(torch.uint8),
        is_bos.view(torch.uint8),
        tables.expert_to_group,
        tables.initial,
        tables.thresholds,
        bal_in,
        t_doc_in,
        phase,
        result.admitted_mask.view(torch.uint8),
        result.bal_out,
        result.t_doc_out,
        result.group_counts,
    )
    w_in = weights
    w_out = result.weights
    fast_decode = T == 1 and K <= WARP_SIZE and not sequential
    chunked = T > 1 and c.B_max <= 127 and not sequential
    scratch: tuple[Tensor, ...] = ()
    if not fast_decode:
        C = (T + PREFILL_CHUNK_SIZE - 1) // PREFILL_CHUNK_SIZE
        scratch = (
            ids.new_empty(ids.shape, dtype=torch.int32),
            ids.new_empty((B, T), dtype=torch.int32),
            ids.new_empty((B, C), dtype=torch.int32),
            ids.new_empty((B, C), dtype=torch.int32),
        )
        if chunked:
            scratch += (
                ids.new_empty((B, c.G, C, c.B_max + 1), dtype=torch.uint8),
                ids.new_empty((B, c.G, C), dtype=torch.uint8),
                ids.new_empty((B, c.G, C), dtype=torch.int32),
            )
    with torch.cuda.device(ids.device):

        def _view(x: Tensor):
            return from_dlpack(x.detach(), assumed_align=x.element_size()).mark_layout_dynamic(leading_dim=x.ndim - 1)

        io_views = tuple(_view(x) for x in io)
        w_views = (_view(w_in), _view(w_out))
        if fast_decode:
            args = (io_views, *w_views)
            entry, constants = _launch_decode, (rule, renormalize)
        else:
            args = (io_views, *w_views, tuple(_view(x) for x in scratch))
            entry, constants = _launch_prefill, (rule, chunked, renormalize)
        stream = cuda_driver.CUstream(torch.cuda.current_stream(ids.device).cuda_stream)
        key = (
            ids.device,
            tuple(x.dtype for x in io) + (w_in.dtype, w_out.dtype),
            rule,
            fast_decode,
            chunked,
            renormalize,
        )
        with _CUTEDSL_LOCK:
            compiled = _CUTEDSL_CACHE.get(key)
            if compiled is None:
                compiled = cute.compile(entry, *args, *constants, stream)
                _CUTEDSL_CACHE[key] = compiled
                if len(_CUTEDSL_CACHE) > MAX_CUTEDSL_CACHE_ENTRIES:
                    _CUTEDSL_CACHE.popitem(last=False)
            else:
                _CUTEDSL_CACHE.move_to_end(key)
        pointers, adapters = compiled.generate_execution_args(*args, stream)
        owners = (adapters, args, stream, io, w_in, w_out, scratch)
        return _PreparedLaunch(compiled, pointers, owners, result, ids.device), result


def prefix_credit_admit(
    ids: Tensor,
    weights: Tensor,
    tables: CreditTables,
    is_valid: Tensor,
    is_bos: Tensor,
    bal_in: Tensor,
    t_doc_in: Tensor,
    seq_phase: Tensor,
    *,
    decode: bool = False,
    renormalize: bool = True,
    logits: Tensor | None = None,
    backend: str = "auto",
) -> CreditResult:
    """Functional causal prefix-credit admission with mass-preserving differentiable weights.

    ``backend="auto"`` dispatches to SM90 CuTeDSL kernels when available on CUDA (for ``B_max <= 127`` in
    prefill or ``K <= 32`` in decode) and falls back cleanly to the pure-PyTorch reference otherwise.
    Pass ``backend="cutedsl"`` to require CuTeDSL explicitly (failing closed on unsupported GPUs).
    """
    if backend not in ("auto", "reference", "cutedsl"):
        raise ValueError(f"Unknown prefix credit backend: {backend!r}")
    _check(ids, weights, tables, is_valid, is_bos, bal_in, t_doc_in, seq_phase, logits=logits)
    if decode and ids.shape[1] != 1:
        raise ValueError("decode requires ids of shape [B, 1, K]")
    args = (ids, weights, tables, is_valid, is_bos, bal_in, t_doc_in, seq_phase)
    c = tables.config
    fast_supported = (ids.shape[1] == 1 and c.K <= WARP_SIZE) or (ids.shape[1] > 1 and c.B_max <= 127)
    use_cutedsl = ids.numel() > 0 and (
        backend == "cutedsl" or (backend == "auto" and ids.is_cuda and cutedsl_available(ids.device) and fast_supported)
    )
    if not use_cutedsl:
        ref = prefix_credit_decode_step_ref if decode else prefix_credit_admit_ref
        return ref(*args, renormalize=renormalize, logits=logits)

    # Normalize any non-unit inner/singleton strides before binding CuTeDSL dynamic layouts.
    norm_args = (
        _unit_inner_stride(ids),
        _unit_inner_stride(weights),
        tables,
        _unit_inner_stride(is_valid),
        _unit_inner_stride(is_bos),
        _unit_inner_stride(bal_in),
        _unit_inner_stride(t_doc_in),
        _unit_inner_stride(seq_phase),
    )
    # When gradients or logit-space softmax normalization are requested, run exact float64 rescaling in PyTorch
    # on top of the bit-exact CuTeDSL admission mask.
    need_torch_rescale = logits is not None or (torch.is_grad_enabled() and weights.requires_grad)
    launch, _ = prepare_cutedsl_launch(*norm_args, decode=decode, renormalize=renormalize and not need_torch_rescale)
    result = launch()
    if need_torch_rescale:
        out_weights = rescale_admitted_weights(weights, result.admitted_mask, preserve_mass=renormalize, logits=logits)
        return result._replace(weights=out_weights)
    return result


def prefix_credit_decode_step(ids: Tensor, *args, **kwargs) -> CreditResult:
    """One-token functional update. Inputs and outputs use the same ranks as prefill."""
    return prefix_credit_admit(ids, *args, decode=True, **kwargs)
