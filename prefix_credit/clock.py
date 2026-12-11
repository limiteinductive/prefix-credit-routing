"""Integer document clock. All metadata is explicit, never inferred from IDs."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from math import gcd
import torch
from torch import Tensor


@dataclass(frozen=True)
class TokenMetadata:
    """Immutable per-batch metadata; treat its tensor contents as read-only."""

    is_valid: Tensor
    is_bos: Tensor
    is_eos: Tensor
    doc_has_eos: Tensor

    def __post_init__(self) -> None:
        fields = (self.is_valid, self.is_bos, self.is_eos, self.doc_has_eos)
        if self.is_valid.ndim not in (1, 2) or any(
            x.shape != self.is_valid.shape
            or x.dtype != torch.bool
            or x.device != self.is_valid.device
            for x in fields
        ):
            raise ValueError(
                "Metadata must be equally shaped bool [T] or [B,T] tensors"
            )
        if bool(
            ((self.is_bos | self.is_eos | self.doc_has_eos) & ~self.is_valid).any()
        ):
            raise ValueError("Padding cannot carry document markers")
        if bool((self.is_eos & ~self.doc_has_eos).any()):
            raise ValueError("EOS must be certified")


    def slice(self, start: int, end: int) -> TokenMetadata:
        return TokenMetadata(
            *(
                x[..., start:end]
                for x in (self.is_valid, self.is_bos, self.is_eos, self.doc_has_eos)
            )
        )

    def batched(self) -> TokenMetadata:
        return self if self.is_valid.ndim == 2 else self._batched

    @cached_property
    def _batched(self) -> TokenMetadata:
        return TokenMetadata(
            *(
                x.unsqueeze(0)
                for x in (self.is_valid, self.is_bos, self.is_eos, self.doc_has_eos)
            )
        )

    @classmethod
    def from_cu_seqlens(cls, cu_seqlens: Tensor, seq_len: int, doc_has_eos):
        if (
            cu_seqlens.ndim != 1
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
            or seq_len < 0
        ):
            raise ValueError("Expected one-dimensional integer packed offsets")
        bounds = cu_seqlens.tolist()
        if (
            not bounds
            or bounds[0] != 0
            or bounds[-1] > seq_len
            or any(a >= b for a, b in zip(bounds, bounds[1:]))
        ):
            raise ValueError("Invalid packed offsets")
        complete = (
            [doc_has_eos] * (len(bounds) - 1)
            if isinstance(doc_has_eos, bool)
            else list(doc_has_eos)
        )
        if len(complete) != len(bounds) - 1:
            raise ValueError("One completion flag per document")
        valid, bos, eos, cert = (
            torch.zeros(seq_len, dtype=torch.bool, device=cu_seqlens.device)
            for _ in range(4)
        )
        for a, b, h in zip(bounds, bounds[1:], complete):
            valid[a:b] = True
            bos[a] = True
            eos[b - 1] = h
            cert[a:b] = h
        return cls(valid, bos, eos, cert)

    def check_continuation(self, t_doc=None, doc_complete=None, ended=None):
        m = self.batched()
        if t_doc is None:
            m._check_fresh_document
            return
        first = m.is_valid & (m.is_valid.long().cumsum(1) == 1)
        cont = first & ~m.is_bos
        if ended is not None and bool(
            (first & m.is_bos & (t_doc[:, None] > 0) & ~ended[:, None]).any()
        ):
            raise ValueError("Document must reach true EOS before another BOS")
        if ended is not None and bool((cont & ended[:, None]).any()):
            raise ValueError("Valid token after EOS must start a new document")
        if doc_complete is not None and bool(
            (cont & (m.doc_has_eos != doc_complete[:, None])).any()
        ):
            raise ValueError("Inconsistent doc_has_eos across chunks")
        if bool((cont & (t_doc[:, None] == 0)).any()):
            raise ValueError("Document continuation requires forward state")

    @cached_property
    def _check_fresh_document(self) -> bool:
        first = self.is_valid & (self.is_valid.long().cumsum(1) == 1)
        if bool((first & ~self.is_bos).any()):
            raise ValueError("Document continuation requires forward state")
        return True

    @cached_property
    def _fresh_document_cache(self) -> dict:
        return {}

    def fresh_document_geometry(self, dtype: torch.dtype):
        """Positions and flags shared by layers starting from zero state."""
        m = self.batched()
        m.check_continuation()
        cache = m._fresh_document_cache
        if dtype not in cache:
            zero = torch.zeros(
                m.is_valid.shape[0], dtype=dtype, device=m.is_valid.device
            )
            flags = torch.zeros_like(zero, dtype=torch.bool)
            t, t_end = document_positions(m, zero)
            complete, ended = m.document_flags(flags, flags)
            cache[dtype] = t, t_end, complete, ended
        return cache[dtype]

    @cached_property
    def _packing_checks(self) -> set[tuple[bool, bool]]:
        return set()

    def document_flags(self, complete, ended):
        m = self.batched()
        if m.is_valid.shape[1]:
            idx = torch.arange(m.is_valid.shape[1], device=m.is_valid.device)
            last = torch.where(m.is_valid, idx, -1).amax(1)
            at = last.clamp_min(0)[:, None]
            complete = torch.where(
                last >= 0, m.doc_has_eos.gather(1, at).squeeze(1), complete
            )
            ended = torch.where(last >= 0, m.is_eos.gather(1, at).squeeze(1), ended)
        return complete, ended

    def check_packing(
        self, *, training: bool = False, has_suffix: bool = False
    ) -> None:
        """Reject synthetic resets and inconsistent document certificates.

        A complete document may cross a chunk boundary in training only when
        its reverse summary is supplied. A truncated document can only be last.
        """
        m = self.batched()
        key = (training, has_suffix)
        if key in m._packing_checks:
            return
        if not m.is_valid.shape[1]:
            m._packing_checks.add(key)
            return
        idx = torch.arange(m.is_valid.shape[1], device=m.is_valid.device)
        prev = torch.where(m.is_valid, idx, -1).cummax(1).values
        prior = torch.cat((prev.new_full((prev.shape[0], 1), -1), prev[:, :-1]), 1)
        has_prior = prior >= 0
        at = prior.clamp_min(0)
        ended = m.is_eos.gather(1, at)
        cert = m.doc_has_eos.gather(1, at)
        both = m.is_valid & has_prior
        if bool((both & m.is_bos & ~ended).any()):
            raise ValueError("Document must reach true EOS before another BOS")
        if bool((both & ~m.is_bos & ended).any()):
            raise ValueError("Valid token after EOS must start a new document")
        if bool((both & ~m.is_bos & ~ended & (cert != m.doc_has_eos)).any()):
            raise ValueError("Inconsistent doc_has_eos within a document")
        if training and not has_suffix:
            last = prev[:, -1:]
            at = last.clamp_min(0)
            incomplete = (
                (last >= 0) & m.doc_has_eos.gather(1, at) & ~m.is_eos.gather(1, at)
            )
            if bool(incomplete.any()):
                raise ValueError(
                    "Complete document crosses chunk boundary without reverse summary"
                )
        m._packing_checks.add(key)


@dataclass(frozen=True)
class RefillClock:
    N: int
    P: int
    Q: int
    shard_phases: bool = False
    base_refill: int = 0
    inv_q: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if (
            self.N <= 0
            or self.base_refill < 0
            or not (
                (0 < self.P <= self.Q <= 32768)
                or (self.base_refill > 0 and self.P == 0 and self.Q == 1)
            )
        ):
            raise ValueError("Invalid clock ratio")
        object.__setattr__(
            self,
            "inv_q",
            torch.tensor(1.0 / self.Q, dtype=torch.float32, device="cpu").item(),
        )

    @classmethod
    def from_rate(cls, N: int, k_bar: int, c: int) -> RefillClock:
        p = c * k_bar
        g = gcd(p, N)
        return cls(N, p // g, N // g)

    @classmethod
    def from_shard_rate(cls, G: int, k_bar: int, c_shard: float) -> RefillClock:
        rate = Fraction(c_shard * k_bar / G).limit_denominator(1024)
        if rate <= 1:
            return cls(G, rate.numerator, rate.denominator, shard_phases=True)
        base = rate.numerator // rate.denominator
        rem = rate - base
        if rem == 0:
            return cls(G, 0, 1, shard_phases=True, base_refill=base)
        return cls(G, rem.numerator, rem.denominator, shard_phases=True, base_refill=base)

    def phases(self, device: torch.device | str = "cpu") -> Tensor:
        ids = torch.arange(self.N, device=device, dtype=torch.int32)
        return (ids * self.Q // self.N if self.shard_phases else ids) % self.Q

    def refill(self, t: Tensor, seq_phase: Tensor | None = None) -> Tensor:
        if self.P == 0:
            return torch.full(
                (*t.shape, self.N), self.base_refill, dtype=torch.int64, device=t.device
            )
        # Bounded intermediates, including for arbitrarily large int64 positions.
        residue = (t.to(torch.int64) % self.Q).unsqueeze(-1) * (self.P % self.Q)
        if seq_phase is not None:
            sp = seq_phase.to(device=t.device, dtype=torch.int64) % self.Q
            while sp.ndim < t.ndim:
                sp = sp.unsqueeze(-1)
            residue = residue + sp.unsqueeze(-1)
        residue = (residue + self.phases(t.device)) % self.Q
        # Legacy clock refills on the transition (t-1)->t. Pooled shards use
        # the specified forward interval t->(t+1), with the same bounded
        # residue arithmetic (never multiply an unbounded document position).
        if self.shard_phases:
            inc = (residue >= self.Q - self.P).to(torch.int64)
        else:
            inc = (residue < self.P).to(torch.int64)
        return inc + self.base_refill if self.base_refill else inc

    def fluid(self, t: Tensor) -> tuple[Tensor, Tensor]:
        if self.base_refill > 0 or self.P == 0:
            raise ValueError("fluid() requires shard refill rate <= 1 (base_refill == 0)")
        residue = (
            (t % self.Q).to(torch.int32).unsqueeze(-1) * (self.P % self.Q)
            + self.phases(t.device)
        ) % self.Q
        if self.shard_phases:
            # The next decision's refill uses the forward interval at t+1.
            # Preserve f(t)==1 iff the next decision receives a refill.
            residue = (residue + self.P) % self.Q
        rem = ((self.Q - self.P) - residue).clamp_min(0)
        omf = rem.float() * self.inv_q
        return omf, 1.0 - omf


def initial_credits(
    N: int, B_max: int, B_0: float, device: torch.device | str = "cpu"
) -> Tensor:
    b = Fraction(str(B_0))
    # floor(B_0 + e/N) has at most two levels. Compute the exact rational
    # crossover on the host, then generate the vector directly on-device.
    # Unlike torch.tensor(list, device="cuda"), this needs no blocking copy.
    base, rem = divmod(b.numerator, b.denominator)
    crossover = ((b.denominator - rem) * N + b.denominator - 1) // b.denominator
    return (
        base + (torch.arange(N, device=device, dtype=torch.int64) >= crossover).long()
    ).clamp_max(B_max)


def document_positions(metadata: TokenMetadata, t_doc: Tensor) -> tuple[Tensor, Tensor]:
    m = metadata.batched()
    if not m.is_valid.shape[1]:
        return t_doc[:, None][:, :0], t_doc.clone()
    n = m.is_valid.to(t_doc.dtype).cumsum(1, dtype=t_doc.dtype)
    base = torch.where(m.is_bos, n - 1, -t_doc[:, None]).cummax(1).values
    t = n - base
    return t, t[:, -1]
