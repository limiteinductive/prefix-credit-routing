"""Exact rational refill clock, initial credit distribution, and differentiable weight rescaling."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

import torch
from torch import Tensor

MAX_CLOCK_DENOM = 1024


def _floor_rational(exact: Fraction, max_denominator: int = MAX_CLOCK_DENOM) -> Fraction:
    """Largest fraction ``p / q <= exact`` with ``1 <= q <= max_denominator`` (conservative for Proposition 1)."""
    if exact.denominator <= max_denominator:
        return exact
    approx = exact.limit_denominator(max_denominator)
    if approx <= exact:
        return approx
    best = Fraction(0, 1)
    for q in range(1, max_denominator + 1):
        p = (exact.numerator * q) // exact.denominator
        cand = Fraction(p, q)
        if cand > best:
            best = cand
    return best


@dataclass(frozen=True)
class RefillClock:
    """Exact integer refill clock with bounded modular arithmetic for arbitrary int64 document positions.

    Group ``g`` refills by ``base_refill + [((pos * P + seq_phase + phase_g) mod Q) >= Q - P]`` at live
    document position ``pos >= 1``, where ``phase_g = g * Q // N``.
    """

    N: int
    P: int
    Q: int
    base_refill: int = 0

    def __post_init__(self) -> None:
        if (
            self.N <= 0
            or self.base_refill < 0
            or not (
                (0 < self.P < self.Q <= 32768)
                or (self.base_refill > 0 and self.P == 0 and self.Q == 1)
            )
        ):
            raise ValueError(
                f"Invalid clock parameters: N={self.N}, base_refill={self.base_refill}, P={self.P}, Q={self.Q}"
            )

    @classmethod
    def from_shard_rate(cls, G: int, k_bar: int, c_shard: float) -> RefillClock:
        """Conservative rational clock for shard refill rate ``c_shard * k_bar / G`` (never rounds upward)."""
        if not (math.isfinite(c_shard) and c_shard > 0 and G > 0 and k_bar > 0):
            raise ValueError(f"Invalid shard refill rate arguments: G={G}, k_bar={k_bar}, c_shard={c_shard}")
        exact = Fraction(str(c_shard)) * k_bar / G
        rate = _floor_rational(exact, MAX_CLOCK_DENOM)
        if rate <= 0:
            raise ValueError(
                f"Shard refill rate {c_shard} * {k_bar} / {G} rounded to zero under max denominator {MAX_CLOCK_DENOM}"
            )
        base, rem_num = divmod(rate.numerator, rate.denominator)
        if rem_num == 0:
            return cls(G, 0, 1, base_refill=base)
        return cls(G, rem_num, rate.denominator, base_refill=base)

    def phases(self, device: torch.device | str = "cpu") -> Tensor:
        """Per-group clock offsets ``g * Q // N`` in ``[0, Q)``, computed in int64 to avoid overflow."""
        ids = torch.arange(self.N, device=device, dtype=torch.int64)
        return (ids * self.Q // self.N) % self.Q

    def refill(self, t: Tensor, seq_phase: Tensor | None = None) -> Tensor:
        """Integer refills ``[... , N]`` at live document positions ``t``."""
        if self.P == 0:
            return torch.full((*t.shape, self.N), self.base_refill, dtype=torch.int64, device=t.device)
        residue = (t.to(torch.int64) % self.Q).unsqueeze(-1) * (self.P % self.Q)
        if seq_phase is not None:
            sp = seq_phase.to(device=t.device, dtype=torch.int64) % self.Q
            while sp.ndim < t.ndim:
                sp = sp.unsqueeze(-1)
            residue = residue + sp.unsqueeze(-1)
        residue = (residue + self.phases(t.device)) % self.Q
        inc = (residue >= self.Q - self.P).to(torch.int64)
        return inc + self.base_refill if self.base_refill else inc


def initial_credits(N: int, B_max: int, B_0: float, device: torch.device | str = "cpu") -> Tensor:
    """Exact staggered initial balance ``min(B_max, floor(B_0 + g / N))`` generated directly on-device."""
    b = Fraction(str(B_0))
    base, rem = divmod(b.numerator, b.denominator)
    crossover = ((b.denominator - rem) * N + b.denominator - 1) // b.denominator
    return (base + (torch.arange(N, device=device, dtype=torch.int64) >= crossover).long()).clamp_max(B_max)


def rescale_admitted_weights(
    weights: Tensor,
    admitted_mask: Tensor,
    *,
    preserve_mass: bool = True,
    target_mass: float | None = None,
    logits: Tensor | None = None,
) -> Tensor:
    """Zeroes blocked routes and optionally rescales admitted routes to preserve proposed weight mass (Algorithm 1).

    Computes the normalization in float64 without an artificial epsilon floor so arbitrarily small positive
    admitted weights preserve exact mass and finite gradients (an all-dropped token outputs zero). When
    ``logits`` are supplied for a softmax router, normalizes admitted candidates directly in float64 logit
    space to avoid FP32 probability underflow and gradient overflow under extreme logit gaps.
    """
    admitted_f64 = torch.where(admitted_mask, weights.to(torch.float64), 0.0)
    if not preserve_mass:
        return admitted_f64.to(weights.dtype)

    mass = weights.to(torch.float64).sum(dim=-1, keepdim=True) if target_mass is None else float(target_mass)
    if logits is not None:
        has_admitted = admitted_mask.any(dim=-1, keepdim=True)
        masked_logits = torch.where(admitted_mask, logits.to(torch.float64), -float("inf"))
        safe_logits = torch.where(has_admitted, masked_logits, 0.0)
        normalized = torch.where(has_admitted, torch.softmax(safe_logits, dim=-1), 0.0)
        return (normalized * mass).to(weights.dtype)

    admitted_sum = admitted_f64.sum(dim=-1, keepdim=True)
    has_mass = admitted_sum > 0.0
    safe_denom = torch.where(has_mass, admitted_sum, torch.ones_like(admitted_sum))
    rescaled = torch.where(has_mass, (admitted_f64 / safe_denom) * mass, 0.0)
    return rescaled.to(weights.dtype)
