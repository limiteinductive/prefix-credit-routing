"""Prefix-credit admission for ranked token-choice routes, with functional state I/O."""

from dataclasses import dataclass
from functools import cached_property
import math
from threading import Lock
from typing import NamedTuple, Optional

import torch
from torch import Tensor

from prefix_credit.clock import RefillClock, initial_credits

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.memory import SmemAllocator
    from cutlass.cute.runtime import from_dlpack
    import cuda.bindings.driver as cuda_driver
except (ImportError, OSError):
    cute = None


def cutedsl_available():
    return cute is not None and torch.cuda.is_available()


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

    def __post_init__(self):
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

    @cached_property
    def clock(self):
        return RefillClock.from_shard_rate(self.G, self.K, self.c_shard)


@dataclass(frozen=True)
class CreditTables:
    config: PrefixCreditConfig
    expert_to_group: Tensor
    initial: Tensor
    thresholds: Tensor

    @classmethod
    def build(cls, config, device, expert_to_group=None):
        """Materialize immutable layer constants once, validating EPLB placement at setup."""
        c = config
        if expert_to_group is None:
            mapping = torch.arange(c.N, device=device) * c.G // c.N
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
    admitted_mask: Tensor  # [B,T,K]
    weights: Tensor  # [B,T,K]
    bal_out: Tensor  # [B,G] int32
    t_doc_out: Tensor  # [B] int64
    group_counts: Tensor  # [B,G] int64, one contribution per sequence and destination


def _check(ids, weights, tables, valid, bos, bal, pos, phase):
    if ids.ndim != 3 or ids.shape[-1] != tables.config.K or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected int32/int64 ranked expert IDs [B,T,K]")
    B, T, _ = ids.shape
    if weights.shape != ids.shape or weights.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Expected fp16, bf16 or fp32 weights matching the shortlist")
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


def _combine(weights, mask, renormalize):
    live = torch.where(mask, weights.float(), 0.0)
    if renormalize:
        live = live / live.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return live.to(weights.dtype)


def prefix_credit_admit_ref(
    ids, weights, tables, is_valid, is_bos, bal_in, t_doc_in, seq_phase, *, renormalize=True
):
    """Torch oracle. Padding preserves state. Out-of-range route slots are absent.

    Phase may be per sequence or per token, including inside a packed document.
    Both state outputs have independent storage even for an empty chunk.
    """
    _check(ids, weights, tables, is_valid, is_bos, bal_in, t_doc_in, seq_phase)
    c = tables.config
    B, T, K = ids.shape
    bal, pos = bal_in.clone().long(), t_doc_in.clone()
    counts = torch.zeros_like(bal)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    present = (ids >= 0) & (ids < c.N)
    groups = tables.expert_to_group[ids.long().clamp(0, c.N - 1)].long()
    for t in range(T):
        valid = is_valid[:, t]
        reset = valid & is_bos[:, t]
        pos = torch.where(reset, 1, pos + valid.long())
        phase = seq_phase if seq_phase.ndim == 1 else seq_phase[:, t]
        available = torch.where(reset[:, None], tables.initial, bal) + c.clock.refill(pos, phase)
        bal = torch.where(valid[:, None], available.clamp_max(c.B_max), bal)
        prior = torch.zeros_like(bal)
        for r in range(K):
            group = groups[:, t, r : r + 1]
            candidate = (valid & present[:, t, r])[:, None]
            admit = candidate & (bal.gather(1, group) >= tables.thresholds[r])
            if c.per_token_shard_cap is not None:
                admit = admit & (prior.gather(1, group) < c.per_token_shard_cap)
                prior.scatter_add_(1, group, candidate.long())
            bal.scatter_add_(1, group, -admit.long())
            counts.scatter_add_(1, group, admit.long())
            mask[:, t, r] = admit[:, 0]
    return CreditResult(mask, _combine(weights, mask, renormalize), bal.int(), pos, counts)


def prefix_credit_decode_step_ref(ids, *args, **kwargs):
    if ids.ndim != 3 or ids.shape[1] != 1:
        raise ValueError("decode requires [B,1,K]")
    return prefix_credit_admit_ref(ids, *args, **kwargs)


if cute is not None:

    @cute.jit
    def _mod32(x, q: cutlass.Constexpr):
        # Unsigned, bounded numerator and compile-time denominator.
        return cutlass.Int32(cutlass.Uint32(x) % cutlass.Uint32(q))

    @cute.jit
    def _signed_residue(x, q: cutlass.Constexpr):
        # Reducing just the low word is wrong for non-power-of-two periods.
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
    def _group_phase(g, q: cutlass.Constexpr, groups: cutlass.Constexpr):
        if cutlass.const_expr(groups * q <= 2**32):
            offset = cutlass.Uint32(g) * cutlass.Uint32(q) // cutlass.Uint32(groups)
        else:
            offset = cutlass.Uint64(g) * cutlass.Uint64(q) // cutlass.Uint64(groups)
        return cutlass.Int32(offset)

    @cute.jit
    def _wrap(x, q: cutlass.Constexpr):
        return cutlass.select_(x >= q, x - q, x)

    @cute.jit
    def _owner(ids, mapping, b, t, r):
        eid = ids[b, t, r]
        group = cutlass.Int32(-1)
        if (eid >= 0) & (eid < mapping.shape[0]):
            group = mapping[eid]
        return group

    @cute.jit
    def _append_summary(left, right):
        # Nonnegative n means "add n". ~n means "reset, then add n".
        return cutlass.select_(right < 0, right, cutlass.select_(left < 0, left - right, left + right))

    @cute.jit
    def _warp_prefix(summary, lane):
        for i in cutlass.range_constexpr(5):
            prev = cute.arch.shuffle_sync_up(summary, 1 << i)
            if lane >= 1 << i:
                summary = _append_summary(prev, summary)
        return summary

    @cute.kernel
    def prefill_prepare_chunk(io, work, cfg: cutlass.Constexpr):
        ids, valid, bos, mapping, _, _, _, _, phase, _, _, _, _ = io
        groups, clock, summaries, _ = work
        _, _, _, p, q = cfg
        b, c, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        carried = cutlass.Int32(0)
        for half in cutlass.range_constexpr(2):
            t = c * 64 + half * 32 + lane
            live = cutlass.Boolean(False)
            reset = cutlass.Boolean(False)
            if t < ids.shape[1]:
                live = valid[b, t] != 0
                reset = live & (bos[b, t] != 0)
            prefix = _warp_prefix(cutlass.select_(reset, -2, cutlass.Int32(live)), lane)
            prefix = _append_summary(carried, prefix)
            carried = cute.arch.shuffle_sync(prefix, 31)
            if t < ids.shape[1]:
                # Store local clock residue and whether to add the incoming
                # chunk residue. A valid BOS already owns position one.
                code = cutlass.Int32(-1)
                if live:
                    n = cutlass.select_(prefix < 0, ~prefix, prefix)
                    residue = _mod32(n * p + _signed_residue(phase[b, t], q), q)
                    code = residue | (cutlass.Int32(prefix >= 0) << 10) | (cutlass.Int32(reset) << 11)
                    if cutlass.const_expr(((1 << 64) * p) % q != 0):
                        code = code | (n << 12)
                clock[b, t] = code
                for r in cutlass.range_constexpr(ids.shape[2]):
                    groups[b, t, r] = _owner(ids, mapping, b, t, r)
        if lane == 31:
            summaries[b, c] = carried

    @cute.kernel
    def prefill_clock_starts(io, work, cfg: cutlass.Constexpr):
        _, _, _, _, _, _, _, pos_in, _, _, _, pos_out, _ = io
        _, _, summaries, starts = work
        _, _, _, p, q = cfg
        b, _, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        carry = pos_in[b]
        C = starts.shape[1]
        for tile in cutlass.range((C + 31) // 32, unroll=1):
            c = tile * 32 + lane
            summary = cutlass.Int32(0)
            if c < C:
                summary = summaries[b, c]
            inclusive = _warp_prefix(summary, lane)
            before = cute.arch.shuffle_sync_up(inclusive, 1)
            if lane == 0:
                before = cutlass.Int32(0)
            if c < C:
                pos = cutlass.select_(before < 0, cutlass.Int64(~before), carry + before)
                incoming = _mod32(_signed_residue(pos, q) * p, q)
                if cutlass.const_expr(((1 << 64) * p) % q != 0):
                    # Match signed int64 t_doc rollover inside this chunk.
                    distance = cutlass.Int32(65)
                    if pos > (1 << 63) - 65:
                        distance = cutlass.Int32(((1 << 63) - 1) - pos) + 1
                    incoming = incoming | (distance << 10)
                starts[b, c] = incoming
            last = cute.arch.shuffle_sync(inclusive, 31)
            carry = cutlass.select_(last < 0, cutlass.Int64(~last), carry + last)
        if lane == 0:
            pos_out[b] = carry

    @cute.jit
    def _refill_code(code, incoming, offset, cfg: cutlass.Constexpr):
        _, _, base, p, q = cfg
        continues = (code & 1024) != 0
        residue = _wrap((code & 1023) + cutlass.select_(continues, incoming & 1023, 0), q)
        if cutlass.const_expr(((1 << 64) * p) % q != 0):
            rolled = continues & ((code >> 12) >= (incoming >> 10))
            adjust = q - ((1 << 64) * p) % q
            residue = _wrap(residue + cutlass.select_(rolled, adjust, 0), q)
        inc = base + cutlass.Int32(_wrap(residue + offset, q) >= q - p)
        # Padding is the identity. A negative refill encodes a live reset.
        return cutlass.select_(code < 0, 0, cutlass.select_((code & 2048) != 0, ~inc, inc))

    @cute.jit
    def _credit(balance, refill, initial, capacity: cutlass.Constexpr):
        inc = cutlass.select_(refill < 0, ~refill, refill)
        b = cutlass.select_(refill < 0, initial, balance)
        return cutlass.min(b, capacity - inc) + inc

    @cute.jit
    def _thresholds(table):
        reg = cute.make_rmem_tensor((table.shape[0],), cutlass.Int32)
        for r in cutlass.range_constexpr(table.shape[0]):
            reg[r] = table[r]
        return reg

    @cute.jit
    def _stage_chunk(
        io, work, bits, refills, b, g, c, tid, threads: cutlass.Constexpr, cfg: cutlass.Constexpr
    ):
        _, _, _, _, b0, _, _, _, _, _, _, _, _ = io
        groups, clock, _, starts = work
        _, cap, _, _, q = cfg
        K = groups.shape[2]
        incoming = starts[b, c]
        offset = _group_phase(g, q, b0.shape[0])
        for stripe in cutlass.range_constexpr((64 + threads - 1) // threads):
            i = stripe * threads + tid
            if i < 64:
                t = c * 64 + i
                code = cutlass.Int32(-1)
                if t < groups.shape[1]:
                    code = clock[b, t]
                refills[i] = _refill_code(code, incoming, offset, cfg)
                prior = cutlass.Int32(0)
                for word in cutlass.range_constexpr((K + 31) // 32):
                    eligible = cutlass.Uint32(0)
                    if code >= 0:
                        for j in cutlass.range_constexpr(min(32, K - word * 32)):
                            match = groups[b, t, word * 32 + j] == g
                            eligible = eligible | (cutlass.Uint32(match & (prior < cap)) << j)
                            prior = prior + cutlass.Int32(match)
                    bits[i, word] = eligible
        cute.arch.sync_threads()

    @cute.jit
    def _spend(balance, bits, i, thresholds):
        K = thresholds.shape[0]
        for word in cutlass.range_constexpr((K + 31) // 32):
            eligible = bits[i, word]
            if eligible != 0:
                for j in cutlass.range_constexpr(min(32, K - word * 32)):
                    take = ((eligible & (1 << j)) != 0) & (balance >= thresholds[word * 32 + j])
                    balance = balance - cutlass.Int32(take)
        return balance

    @cute.kernel
    def prefill_chunk_lut(io, work, lut, cfg: cutlass.Constexpr, threads: cutlass.Constexpr):
        b, g, c = cute.arch.block_idx()
        s, _, _ = cute.arch.thread_idx()
        K = io[0].shape[2]
        smem = SmemAllocator()
        refills = smem.allocate_tensor(cutlass.Int32, cute.make_layout(64))
        bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((64, (K + 31) // 32)))
        _stage_chunk(io, work, bits, refills, b, g, c, s, threads, cfg)
        if s <= cfg[0]:
            thresholds = _thresholds(io[5])
            initial = io[4][g]
            balance = s
            for i in cutlass.range(64, unroll=1):
                balance = _credit(balance, refills[i], initial, cfg[0])
                balance = _spend(balance, bits, i, thresholds)
            lut[b, g, c, s] = cutlass.Uint8(balance)

    @cute.kernel
    def prefill_chunk_compose(io, lut, balances):
        b, g, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if tid == 0:
            balance = io[6][b, g]
            for c in cutlass.range(lut.shape[2], unroll=1):
                balances[b, g, c] = cutlass.Uint8(balance)
                balance = cutlass.Int32(lut[b, g, c, balance])
            io[10][b, g] = balance

    @cute.kernel
    def prefill_chunk_emit(io, work, balances, chunk_counts, cfg: cutlass.Constexpr):
        b, g, c = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        groups = work[0]
        K = groups.shape[2]
        smem = SmemAllocator()
        refills = smem.allocate_tensor(cutlass.Int32, cute.make_layout(64))
        bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((64, (K + 31) // 32)))
        available = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(64))
        _stage_chunk(io, work, bits, refills, b, g, c, tid, 64, cfg)
        thresholds = _thresholds(io[5])
        if tid == 0:
            initial = io[4][g]
            balance = cutlass.Int32(balances[b, g, c])
            count = cutlass.Int32(0)
            for i in cutlass.range(64, unroll=1):
                start = _credit(balance, refills[i], initial, cfg[0])
                available[i] = cutlass.Uint8(start)
                balance = _spend(start, bits, i, thresholds)
                count = count + (start - balance)
            chunk_counts[b, g, c] = count
        cute.arch.sync_threads()
        t = c * 64 + tid
        if t < groups.shape[1]:
            balance = cutlass.Int32(available[tid])
            for r in cutlass.range_constexpr(K):
                # Every slot has one writer. Group zero owns invalid expert IDs.
                owner = cutlass.max(groups[b, t, r], 0)
                if owner == g:
                    eligible = bits[tid, r // 32]
                    take = ((eligible & (1 << (r % 32))) != 0) & (balance >= thresholds[r])
                    io[9][b, t, r] = cutlass.Uint8(take)
                    balance = balance - cutlass.Int32(take)

    @cute.kernel
    def prefix_credit_prefill_scan(io, work, cfg: cutlass.Constexpr):
        # Large-capacity fallback and selectable sequential timing baseline.
        b, g, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if tid == 0:
            groups, clock, _, starts = work
            capacity, cap, _, _, q = cfg
            initial = io[4][g]
            thresholds = _thresholds(io[5])
            offset = _group_phase(g, q, io[4].shape[0])
            balance = io[6][b, g]
            count = cutlass.Int64(0)
            for c in cutlass.range(starts.shape[1], unroll=1):
                incoming = starts[b, c]
                for i in cutlass.range(64, unroll=1):
                    t = c * 64 + i
                    if t < groups.shape[1]:
                        code = clock[b, t]
                        balance = _credit(
                            balance, _refill_code(code, incoming, offset, cfg), initial, capacity
                        )
                        prior = cutlass.Int32(0)
                        for r in cutlass.range_constexpr(groups.shape[2]):
                            group = groups[b, t, r]
                            if cutlass.max(group, 0) == g:
                                present = (group >= 0) & (code >= 0)
                                take = present & (prior < cap) & (balance >= thresholds[r])
                                io[9][b, t, r] = cutlass.Uint8(take)
                                balance = balance - cutlass.Int32(take)
                                prior = prior + cutlass.Int32(present)
                                count = count + cutlass.Int64(take)
            io[10][b, g] = balance
            io[12][b, g] = count

    @cute.kernel
    def prefix_credit_decode_scan(io, weights, out, cfg: cutlass.Constexpr, renorm: cutlass.Constexpr):
        # Warp zero updates eight shard states per CTA. Warp one of tile zero
        # computes each rank against its own shard and combines the row.
        ids, valid, bos, mapping, b0, table, bal_in, pos_in, phase, mask, bal_out, pos_out, counts = io
        capacity, cap, base, p, q = cfg
        b, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid & 31
        if (tid < 32) | (tile == 0):
            owner = cutlass.Int32(-1)
            threshold = cutlass.Int32(1)
            if lane < ids.shape[2]:
                owner = _owner(ids, mapping, b, 0, lane)
                threshold = table[lane]
            g = cutlass.select_(tid < 32, tile * 8 + lane, owner)
            safe = cutlass.min(cutlass.max(g, 0), b0.shape[0] - 1)
            live = valid[b, 0] != 0
            reset = live & (bos[b, 0] != 0)
            pos = cutlass.select_(reset, cutlass.Int64(1), pos_in[b] + cutlass.Int64(live))
            residue = _mod32(_signed_residue(pos, q) * p + _signed_residue(phase[b, 0], q), q)
            inc = base + cutlass.Int32(_wrap(residue + _group_phase(safe, q, b0.shape[0]), q) >= q - p)
            balance = _credit(bal_in[b, safe], cutlass.select_(reset, ~inc, inc), b0[safe], capacity)
            balance = cutlass.select_(live, balance, bal_in[b, safe])
            prior = cutlass.Int32(0)
            count = cutlass.Int32(0)
            admitted = cutlass.Boolean(False)
            for r in cutlass.range_constexpr(ids.shape[2]):
                dest = cute.arch.shuffle_sync(owner, r)
                bar = cute.arch.shuffle_sync(threshold, r)
                present = live & (dest == g) & (g >= 0)
                take = present & (prior < cap) & (balance >= bar)
                prior = prior + cutlass.Int32(present)
                count = count + cutlass.Int32(take)
                balance = balance - cutlass.Int32(take)
                if lane == r:
                    admitted = take
            if (tid < 8) & (g < b0.shape[0]):
                bal_out[b, g] = balance
                counts[b, g] = cutlass.Int64(count)
                if g == 0:
                    pos_out[b] = pos
            if tid >= 32:
                w = cutlass.Float32(0.0)
                if admitted:
                    w = cutlass.Float32(weights[b, 0, lane])
                denom = cutlass.Float32(1.0)
                if cutlass.const_expr(renorm):
                    total = cutlass.Float32(0.0)
                    for r in cutlass.range_constexpr(ids.shape[2]):
                        total = total + cute.arch.shuffle_sync(w, r)
                    denom = cute.math.max(total, cutlass.Float32(1e-9))
                if lane < ids.shape[2]:
                    mask[b, 0, lane] = cutlass.Uint8(admitted)
                    out[b, 0, lane] = out.element_type(w / denom)

    @cute.kernel
    def prefix_credit_combine(
        weights, mask, out, counts, chunks, chunked: cutlass.Constexpr, renorm: cutlass.Constexpr
    ):
        b, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        t = tile * 128 + tid
        K = weights.shape[2]
        if t < weights.shape[1]:
            values = cute.make_rmem_tensor((K,), cutlass.Float32)
            mask_row = cute.make_rmem_tensor((K,), mask.element_type)
            weight_row = cute.make_rmem_tensor((K,), weights.element_type)
            cute.autovec_copy(mask[b, t, None], mask_row)
            cute.autovec_copy(weights[b, t, None], weight_row)
            total = cutlass.Float32(0.0)
            for r in cutlass.range_constexpr(K):
                w = cutlass.select_(mask_row[r] != 0, cutlass.Float32(weight_row[r]), 0.0)
                values[r] = w
                total = total + w
            denom = cutlass.Float32(1.0)
            if cutlass.const_expr(renorm):
                denom = cute.math.max(total, cutlass.Float32(1e-9))
            for r in cutlass.range_constexpr(K):
                weight_row[r] = out.element_type(values[r] / denom)
            cute.autovec_copy(weight_row, out[b, t, None])
        if cutlass.const_expr(chunked):
            g = tile * 4 + (tid >> 5)
            lane = tid & 31
            if g < counts.shape[1]:
                count = cutlass.Int64(0)
                for stripe in cutlass.range((chunks.shape[2] + 31) // 32, unroll=1):
                    c = stripe * 32 + lane
                    if c < chunks.shape[2]:
                        count = count + cutlass.Int64(chunks[b, g, c])
                for i in cutlass.range_constexpr(5):
                    count = count + cute.arch.shuffle_sync_bfly(count, 1 << i)
                if lane == 0:
                    counts[b, g] = count

    @cute.jit
    def _launch_decode(
        io, weights, out, cfg: cutlass.Constexpr, renorm: cutlass.Constexpr, stream: cuda_driver.CUstream
    ):
        B, _, _ = weights.shape
        G = io[4].shape[0]
        prefix_credit_decode_scan(io, weights, out, cfg, renorm).launch(
            grid=(B, (G + 7) // 8, 1), block=(64, 1, 1), stream=stream
        )

    @cute.jit
    def _launch_prefill(
        io,
        weights,
        out,
        scratch,
        cfg: cutlass.Constexpr,
        chunked: cutlass.Constexpr,
        renorm: cutlass.Constexpr,
        stream: cuda_driver.CUstream,
    ):
        B, T, _ = weights.shape
        G = io[4].shape[0]
        C = (T + 63) // 64
        work = scratch[:4]
        counts = io[12]
        prefill_prepare_chunk(io, work, cfg).launch(grid=(B, C, 1), block=(32, 1, 1), stream=stream)
        prefill_clock_starts(io, work, cfg).launch(grid=(B, 1, 1), block=(32, 1, 1), stream=stream)
        tiles = (T + 127) // 128
        if cutlass.const_expr(chunked):
            lut, balances, counts = scratch[4:]
            threads = (cfg[0] + 32) // 32 * 32
            prefill_chunk_lut(io, work, lut, cfg, threads).launch(
                grid=(B, G, C), block=(threads, 1, 1), stream=stream
            )
            prefill_chunk_compose(io, lut, balances).launch(grid=(B, G, 1), block=(32, 1, 1), stream=stream)
            prefill_chunk_emit(io, work, balances, counts, cfg).launch(
                grid=(B, G, C), block=(64, 1, 1), stream=stream
            )
            tiles = max(tiles, (G + 3) // 4)
        else:
            prefix_credit_prefill_scan(io, work, cfg).launch(grid=(B, G, 1), block=(32, 1, 1), stream=stream)
        prefix_credit_combine(weights, io[9], out, io[12], counts, chunked, renorm).launch(
            grid=(B, tiles, 1), block=(128, 1, 1), stream=stream
        )


_compiled = {}
_compile_lock = Lock()


@dataclass
class _PreparedLaunch:
    program: object
    arguments: list
    # Argument pointers borrow the adapter objects, stream and tensor storage.
    owners: tuple
    result: CreditResult

    def __call__(self):
        with torch.cuda.device(self.result.weights.device):
            self.program.run_compiled_program(self.arguments)
        return self.result


def prepare_cutedsl_launch(
    ids,
    weights,
    tables,
    is_valid,
    is_bos,
    bal_in,
    t_doc_in,
    seq_phase,
    *,
    decode=False,
    renormalize=True,
    sequential=False,
):
    """Bind fixed pointers on the current CUDA stream. Each call overwrites every output.

    Returns (launch, output). Intended for repeated inference/profiling. Keep all inputs
    fixed during replay. Input balances must be in [0, B_max]. Use prefix_credit_admit
    for differentiable weights. sequential=True selects the prefill benchmark control.
    """
    _check(ids, weights, tables, is_valid, is_bos, bal_in, t_doc_in, seq_phase)
    B, T, _ = ids.shape
    if decode and T != 1:
        raise ValueError("decode requires [B,1,K]")
    if not B or not T:
        raise ValueError("Prepared launch requires nonempty grid")
    if not (ids.is_cuda and cutedsl_available() and torch.cuda.get_device_capability(ids.device)[0] >= 9):
        raise RuntimeError("CuTeDSL requires NVIDIA SM90+ and cutlass.cute with CUDA bindings")
    c = tables.config
    cfg = (c.B_max, min(c.K, c.per_token_shard_cap or c.K), c.clock.base_refill, c.clock.P, c.clock.Q)
    result = CreditResult(
        torch.empty_like(ids, dtype=torch.bool),
        torch.empty_like(weights),
        torch.empty_like(bal_in),
        torch.empty_like(t_doc_in),
        torch.empty_like(bal_in, dtype=torch.int64),
    )
    phase = seq_phase[:, None].expand(B, T) if seq_phase.ndim == 1 else seq_phase
    # uint8 avoids relying on the DLPack representation of torch.bool.
    tensors = (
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
        weights,
        result.weights,
    )
    fast_decode = T == 1 and c.K <= 32 and not sequential
    chunked = T > 1 and c.B_max <= 127 and not sequential
    scratch = ()
    if not fast_decode:
        C = (T + 63) // 64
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

        def alignment(x):
            address = x.data_ptr()
            return min(16, address & -address)

        def view(x):
            return from_dlpack(x.detach(), assumed_align=alignment(x))

        views = tuple(view(x) for x in tensors)
        args = (views[:-2], *views[-2:])
        if fast_decode:
            entry, constants = _launch_decode, (cfg, renormalize)
        else:
            entry, constants = _launch_prefill, (cfg, chunked, renormalize)
            args += (tuple(view(x) for x in scratch),)
        stream = cuda_driver.CUstream(torch.cuda.current_stream(ids.device).cuda_stream)
        key = (
            ids.device,
            tuple((x.shape, x.stride(), x.dtype, alignment(x)) for x in tensors),
            cfg,
            fast_decode,
            chunked,
            renormalize,
        )
        with _compile_lock:
            compiled = _compiled.get(key)
            if compiled is None:
                compiled = cute.compile(entry, *args, *constants, stream)
                _compiled[key] = compiled
        # 4.9 returns C argument pointers and their adapted Python owners.
        # Bind these per launch closure, never in the executable cache.
        pointers, adapters = compiled.generate_execution_args(*args, stream)
        owners = (adapters, args, stream, tensors, scratch)
        return _PreparedLaunch(compiled, pointers, owners, result), result


class _WeightGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, mask, native, renormalize):
        ctx.save_for_backward(weights, mask)
        ctx.renormalize = renormalize
        return native

    @staticmethod
    def backward(ctx, grad):
        weights, mask = ctx.saved_tensors
        g = grad.float()
        if ctx.renormalize:
            w = torch.where(mask, weights.float(), 0.0)
            total = w.sum(-1, keepdim=True)
            denom = total.clamp_min(1e-9)
            g = (g - (g * (w / denom)).sum(-1, keepdim=True) * (total >= 1e-9)) / denom
        return torch.where(mask, g, 0.0).to(weights.dtype), None, None, None


def prefix_credit_admit(
    ids,
    weights,
    tables,
    is_valid,
    is_bos,
    bal_in,
    t_doc_in,
    seq_phase,
    *,
    decode=False,
    renormalize=True,
    backend="auto",
):
    if backend not in ("auto", "reference", "cutedsl"):
        raise ValueError("Unknown prefix credit backend")
    args = (ids, weights, tables, is_valid, is_bos, bal_in, t_doc_in, seq_phase)
    if backend == "reference" or (backend == "auto" and not ids.is_cuda) or ids.numel() == 0:
        ref = prefix_credit_decode_step_ref if decode else prefix_credit_admit_ref
        return ref(*args, renormalize=renormalize)
    launch, _ = prepare_cutedsl_launch(*args, decode=decode, renormalize=renormalize)
    result = launch()
    if torch.is_grad_enabled() and weights.requires_grad:
        return result._replace(
            weights=_WeightGradient.apply(weights, result.admitted_mask, result.weights, renormalize)
        )
    return result


def prefix_credit_decode_step(ids, *args, **kwargs):
    """One-token functional update. Inputs and outputs use the same ranks as prefill."""
    return prefix_credit_admit(ids, *args, decode=True, **kwargs)
