"""Differentiable geometry of the physical master, with explicit optimization intervals.

These intervals are authored optimization choices, NOT Backbone Sanity thresholds
or a replacement for final structural QC. Coordinates and bond lengths use Angstrom;
angles use degrees. Planarity uses dimensionless sines and chirality a normalized
triple product. Context chains and atoms beyond N/CA/C/O/actual non-Gly CB are ignored.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from rfproteina.encoding import RESIDUES_BY_TOKEN_TYPE, UNIFIED_ATOM37_ENCODING

_GLY = int(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"])
_CANONICAL = tuple(
    int(UNIFIED_ATOM37_ENCODING.token_to_idx[name]) for name in RESIDUES_BY_TOKEN_TYPE["aa"] if name != "UNK"
)
_SCOPE = (0, 1, 2, 4, 3)  # Public atom37: N, CA, C, O, CB.


@dataclass(frozen=True)
class GeometrySeries:
    """One family with stable residue identities; no averaging hides a bad item.

    ``violation`` is exactly distance from [lower, upper]. It is not meaningful
    for degenerate entries: callers must also inspect ``degenerate``. ``penalty``
    includes a positive degeneracy term and remains differentiable and finite.
    An exactly collapsed configuration can have zero gradient by symmetry; it
    must not pass a guard merely because clamped normal vectors returned zero.
    """

    values: Tensor
    violation: Tensor
    degenerate: Tensor
    degeneracy_penalty: Tensor
    residue_index: Tensor
    unit: str
    group: str
    lower: float
    upper: float
    scale: float
    next_residue_involved: bool = False

    @property
    def penalty(self) -> Tensor:
        """Dimensionless squared interval error plus degeneracy penalty, per item."""
        return (self.violation / self.scale).square() + self.degeneracy_penalty


@dataclass(frozen=True)
class GeometryMeasurements:
    families: Mapping[str, GeometrySeries]

    @property
    def all_nondegenerate(self) -> bool:
        return all(not bool(series.degenerate.any()) for series in self.families.values())


@dataclass(frozen=True)
class GeometryComparison:
    nonworsening: Mapping[str, Tensor]

    @property
    def passed(self) -> bool:
        return all(bool(values.all()) for values in self.nonworsening.values())


def interval_violation(values: Tensor, lower: float, upper: float) -> Tensor:
    """Unsigned distance to a closed interval, in the same units as ``values``."""
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError("Interval endpoints must be finite and ordered")
    return torch.maximum(torch.relu(lower - values), torch.relu(values - upper))


def compare_geometry(
    before: GeometryMeasurements,
    after: GeometryMeasurements,
    *,
    normalized_tolerance: float = 1e-5,
) -> GeometryComparison:
    """Compare every item, allowing repairs without compensating another defect.

    Nonworsening compares error divided by the declared family scale. The default
    1e-5 numerical allowance is dimensionless, not a scientific acceptance threshold;
    pass zero to demand exact nonworsening.
    Undefined old or new geometry fails closed rather than comparing fabricated
    values. Repairing a degenerate baseline needs a separately declared policy.
    """
    if isinstance(normalized_tolerance, bool) or not math.isfinite(normalized_tolerance) or normalized_tolerance < 0:
        raise ValueError("normalized_tolerance must be finite and nonnegative")
    if before.families.keys() != after.families.keys():
        raise ValueError("Geometry families changed")
    result = {}
    for name, old in before.families.items():
        new = after.families[name]
        metadata = ("unit", "group", "lower", "upper", "scale", "next_residue_involved")
        if any(getattr(old, key) != getattr(new, key) for key in metadata) or not torch.equal(
            old.residue_index, new.residue_index
        ):
            raise ValueError(f"Geometry definition or residue identities changed for {name}")
        result[name] = (
            ~old.degenerate
            & ~new.degenerate
            & torch.isfinite(old.violation)
            & torch.isfinite(new.violation)
            & (new.violation / new.scale <= old.violation / old.scale + normalized_tolerance)
        )
    return GeometryComparison(result)


def measure_master_geometry(
    decoded: Mapping[str, Tensor],
    *,
    chain_length: int,
    gly_index: int | None = None,
    length_epsilon: float = 1e-6,
    plane_epsilon: float = 1e-6,
) -> GeometryMeasurements:
    """Measure only the first contiguous chain in a public atom37 decoder result.

    Length epsilon is in Angstrom, plane epsilon is the norm of a cross product
    of unit vectors. They detect undefined numerical geometry, not chemistry.
    Missing or nonfinite actual scoped atoms fail explicitly. Extra side chains,
    a Gly CB (even if present), and all context-chain values have no effect.
    """
    if type(chain_length) is not int or chain_length < 2:
        raise ValueError("chain_length must be an integer >= 2")
    if gly_index is not None and gly_index != _GLY:
        raise ValueError("gly_index must match the public RFD4 vocabulary")
    if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (length_epsilon, plane_epsilon)):
        raise ValueError("Degeneracy epsilons must be finite and positive")
    coords, mask = decoded["atom37_coords"], decoded["atom_mask"]
    kinds, padding = decoded["residue_type"], decoded["padding_mask"]
    if coords.ndim != 4 or coords.shape[0] != 1 or coords.shape[2:] != (37, 3):
        raise ValueError("Expected batch-one atom37 coordinates")
    if coords.shape[1] < chain_length or not coords.is_floating_point():
        raise ValueError("Insufficient master coordinates or non-floating coordinates")
    if mask.shape != coords.shape[:-1] or kinds.shape != coords.shape[:2] or padding.shape != kinds.shape:
        raise ValueError("Decoder metadata shapes do not match atom37 coordinates")
    if mask.dtype != torch.bool or padding.dtype != torch.bool:
        raise ValueError("Atom and padding masks must be boolean")
    if any(t.device != coords.device for t in (mask, kinds, padding)):
        raise ValueError("Decoder tensors must be on the same device")
    if kinds.dtype not in (torch.int32, torch.int64):
        raise ValueError("Residue types must use an integer vocabulary")
    seq = kinds[0, :chain_length]
    canonical = torch.tensor(_CANONICAL, device=coords.device, dtype=seq.dtype)
    if not bool(padding[0, :chain_length].all()) or not bool(torch.isin(seq, canonical).all()):
        raise ValueError("The master must contain real, canonical protein residues")
    scoped = mask[0, :chain_length, list(_SCOPE)].clone()
    scoped[:, -1] &= seq != _GLY
    if not bool(scoped[:, :4].all()) or not bool((scoped[:, -1] | (seq == _GLY)).all()):
        raise ValueError("Missing an actual backbone atom or non-Gly CB in the master")
    if not bool(torch.isfinite(coords[0, :chain_length, list(_SCOPE)][scoped]).all()):
        raise FloatingPointError("Nonfinite actual master atom coordinates")
    with torch.autocast(device_type=coords.device.type, enabled=False):
        p = coords[0, :chain_length]
        if p.dtype in (torch.float16, torch.bfloat16):
            p = p.float()
        return _measure(p, seq, length_epsilon, plane_epsilon)


def _measure(p: Tensor, seq: Tensor, length_eps: float, plane_eps: float) -> GeometryMeasurements:
    n, ca, c, o = (p[:, slot] for slot in (0, 1, 2, 4))
    index = torch.arange(len(p), device=p.device)
    families = {}

    def unit(vector: Tensor, epsilon: float) -> tuple[Tensor, Tensor, Tensor]:
        norm = torch.linalg.vector_norm(vector, dim=-1)
        return vector / norm.clamp_min(epsilon).unsqueeze(-1), norm <= epsilon, torch.relu(1 - norm / epsilon).square()

    def add(
        name: str,
        values: Tensor,
        invalid: Tensor,
        penalty: Tensor,
        ids: Tensor,
        unit_name: str,
        group: str,
        lower: float,
        upper: float,
        scale: float,
        *,
        next_residue: bool = False,
    ) -> None:
        families[name] = GeometrySeries(
            values,
            interval_violation(values, lower, upper),
            invalid,
            penalty,
            ids,
            unit_name,
            group,
            lower,
            upper,
            scale,
            next_residue,
        )

    for name, left, right, target in (
        ("N-CA", n, ca, 1.46),
        ("CA-C", ca, c, 1.53),
        ("C-O", c, o, 1.24),
        ("C-N", c[:-1], n[1:], 1.33),
    ):
        lengths = torch.linalg.vector_norm(left - right, dim=-1)
        invalid = lengths <= length_eps
        add(
            name,
            lengths,
            invalid,
            torch.relu(1 - lengths / length_eps).square(),
            index[: len(lengths)],
            "angstrom",
            "bond",
            target - 0.08,
            target + 0.08,
            0.08,
            next_residue=name == "C-N",
        )

    for name, a, b, d, target in (
        ("N-CA-C", n, ca, c, 111),
        ("CA-C-O", ca, c, o, 120),
        ("CA-C-N", ca[:-1], c[:-1], n[1:], 116),
        ("C-N-CA", c[:-1], n[1:], ca[1:], 122),
        ("O-C-N", o[:-1], c[:-1], n[1:], 122.9),
    ):
        u, bad_u, penalty_u = unit(a - b, length_eps)
        v, bad_v, penalty_v = unit(d - b, length_eps)
        invalid = bad_u | bad_v
        cross_norm = torch.linalg.vector_norm(torch.linalg.cross(u, v), dim=-1)
        dot = (u * v).sum(-1)
        # atan2(0, 0) has undefined derivatives; the invalid entry stays flagged.
        safe_dot = torch.where(invalid, torch.ones_like(dot), dot)
        values = torch.atan2(cross_norm, safe_dot) * (180 / math.pi)
        add(
            name,
            values,
            invalid,
            penalty_u + penalty_v,
            index[: len(values)],
            "degree",
            "angle",
            target - 20,
            target + 20,
            20,
            next_residue=len(values) < len(p),
        )

    u, bad_u, pu = unit(ca[:-1] - c[:-1], length_eps)
    v, bad_v, pv = unit(n[1:] - c[:-1], length_eps)
    w, bad_w, pw = unit(o[:-1] - c[:-1], length_eps)
    normal, bad_plane, pp = unit(torch.linalg.cross(u, v), plane_eps)
    planar_limit = math.sin(math.radians(20))
    values = (normal * w).sum(-1)
    add(
        "carbonyl_plane",
        values,
        bad_u | bad_v | bad_w | bad_plane,
        pu + pv + pw + pp,
        index[:-1],
        "dimensionless",
        "plane",
        -planar_limit,
        planar_limit,
        planar_limit,
        next_residue=True,
    )

    u, bad_u, pu = unit(c[:-1] - ca[:-1], length_eps)
    v, bad_v, pv = unit(n[1:] - c[:-1], length_eps)
    w, bad_w, pw = unit(ca[1:] - n[1:], length_eps)
    normal1, bad_plane1, pp1 = unit(torch.linalg.cross(u, v), plane_eps)
    normal2, bad_plane2, pp2 = unit(torch.linalg.cross(v, w), plane_eps)
    values = torch.linalg.vector_norm(torch.linalg.cross(normal1, normal2), dim=-1)
    add(
        "omega_plane",
        values,
        bad_u | bad_v | bad_w | bad_plane1 | bad_plane2,
        pu + pv + pw + pp1 + pp2,
        index[:-1],
        "dimensionless",
        "plane",
        0,
        planar_limit,
        planar_limit,
        next_residue=True,
    )

    actual_cb = seq != _GLY
    u, bad_u, pu = unit(n[actual_cb] - ca[actual_cb], length_eps)
    v, bad_v, pv = unit(c[actual_cb] - ca[actual_cb], length_eps)
    w, bad_w, pw = unit(p[actual_cb, 3] - ca[actual_cb], length_eps)
    values = (torch.linalg.cross(u, v) * w).sum(-1)
    add(
        "chirality",
        values,
        bad_u | bad_v | bad_w,
        pu + pv + pw,
        index[actual_cb],
        "dimensionless",
        "chirality",
        0.05,
        1.0,
        0.05,
    )
    return GeometryMeasurements(families)
