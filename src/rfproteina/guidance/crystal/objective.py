"""Joint shape, local geometry, and exact periodic backbone/CB penalties.

These are optimization restraints, not a molecular force field or final crystal
quality certification. Distances and the shape field use Angstrom throughout.
The periodic sum is directed and divided by ASU chain length (not a claim of
physical energy per cell). Density is soft; it does not veto solvent occupancy.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .geometry import CrystalSpec, MasterAtoms, pair_distances


class DensityField:
    """Fixed world-coordinate signed distance field plus target coverage.

    SDF is negative inside. Array axes are Z,Y,X; origin and voxel spacing are
    X,Y,Z, at voxel CENTERS. No automatic scaling, alignment, or RNG consumption.
    """

    def __init__(
        self,
        sdf_A: Any,
        origin_A: Any,
        voxel_A: Any,
        target_points_A: Any,
        clearance_A: float = 1.0,
        coverage_weight: float = 0.5,
        temperature_A2: float = 1.0,
    ):
        self.sdf = np.array(sdf_A, dtype=float, copy=True)
        self.origin = np.asarray(origin_A, dtype=float)
        self.voxel = np.broadcast_to(np.asarray(voxel_A, dtype=float), (3,)).copy()
        self.targets = np.asarray(target_points_A, dtype=float)
        if self.sdf.ndim != 3 or min(self.sdf.shape) < 2 or not np.isfinite(self.sdf).all():
            raise ValueError("sdf_A must be finite Z,Y,X with at least two voxels per axis")
        if (
            self.origin.shape != (3,)
            or not np.isfinite(self.origin).all()
            or not np.isfinite(self.voxel).all()
            or np.any(self.voxel <= 0)
        ):
            raise ValueError("Finite XYZ origin and positive voxel sizes required")
        if (
            self.targets.ndim != 2
            or self.targets.shape[1] != 3
            or not len(self.targets)
            or not np.isfinite(self.targets).all()
        ):
            raise ValueError("target_points_A must be nonempty finite [K,3]")
        if (
            not np.isfinite([clearance_A, coverage_weight, temperature_A2]).all()
            or clearance_A < 0
            or coverage_weight < 0
            or temperature_A2 <= 0
        ):
            raise ValueError("Invalid density restraint parameters")
        self.clearance = float(clearance_A)
        self.coverage_weight = float(coverage_weight)
        self.temperature = float(temperature_A2)

    @classmethod
    def from_npz(cls, path: str | Path) -> DensityField:
        """Read the documented portable schema, never pickled objects.

        Supply sdf_A or a binary occupancy array; optional target_points_A.
        With occupancy, choose up to 512 reproducible occupied voxel centers.
        """
        with np.load(path, allow_pickle=False) as data:
            origin = np.asarray(data["origin_A"], dtype=float)
            voxel = np.broadcast_to(np.asarray(data["voxel_A"], dtype=float), (3,)).copy()
            if "sdf_A" in data:
                sdf = np.asarray(data["sdf_A"], dtype=float)
                inside = sdf < 0
            else:
                occupancy = np.asarray(data["occupancy"])
                if (
                    occupancy.ndim != 3
                    or not np.isin(occupancy, [0, 1]).all()
                    or not occupancy.any()
                    or occupancy.all()
                ):
                    raise ValueError("occupancy must contain both filled and empty voxels")
                inside = occupancy.astype(bool)
                sdf = distance_transform_edt(~inside, sampling=voxel[::-1]) - distance_transform_edt(
                    inside, sampling=voxel[::-1]
                )
            if "target_points_A" in data:
                targets = np.asarray(data["target_points_A"], dtype=float)
            else:
                zyx = np.argwhere(inside)
                if not len(zyx):
                    raise ValueError("Density has no target material")
                # Evenly spaced indices, independent of global random state.
                ids = np.linspace(0, len(zyx) - 1, min(512, len(zyx)), dtype=int)
                targets = origin + zyx[ids, ::-1] * voxel
        return cls(sdf, origin, voxel, targets)

    def energy(self, points_A: torch.Tensor) -> torch.Tensor:
        if points_A.ndim != 2 or points_A.shape[1] != 3 or not len(points_A):
            raise ValueError("Density input must be nonempty [N,3] coordinates in Angstrom")

        def tensor(x: Any) -> torch.Tensor:
            return torch.as_tensor(x, device=points_A.device, dtype=points_A.dtype)

        origin, voxel = tensor(self.origin), tensor(self.voxel)
        size = tensor(np.asarray(self.sdf.shape[::-1]) - 1)
        index = (points_A - origin) / voxel
        clamped = torch.maximum(torch.minimum(index, size), torch.zeros_like(index))
        sample_grid = (clamped / size * 2 - 1).reshape(1, 1, 1, -1, 3)
        sdf = F.grid_sample(
            tensor(self.sdf)[None, None], sample_grid, mode="bilinear", padding_mode="border", align_corners=True
        ).reshape(-1)
        outside = torch.linalg.vector_norm((index - clamped) * voxel, dim=-1)
        sdf = torch.where(outside > 0, sdf.clamp_min(0) + outside, sdf)
        containment = torch.relu(sdf + self.clearance).square().mean()
        d2 = torch.cdist(tensor(self.targets), points_A).square()
        coverage = (
            -self.temperature * torch.logsumexp(-d2 / self.temperature, dim=1)
            + self.temperature * np.log(len(points_A))
        ).mean()
        return containment + self.coverage_weight * coverage


def _thresholds(kinds_a: np.ndarray, kinds_b: np.ndarray) -> np.ndarray:
    # Scope is N,CA,C,O,CB; typed radii apply only to backbone/backbone.
    radii = np.array([1.265, 1.575, 1.615, 0.945, 0.0])
    threshold = np.full(np.broadcast_shapes(np.shape(kinds_a), np.shape(kinds_b)), 2.2)
    carbon = np.isin(kinds_a, [1, 2, 4]) & np.isin(kinds_b, [1, 2, 4])
    threshold = np.maximum(threshold, np.where(carbon, 3.0, 0))
    typed = np.where((kinds_a < 4) & (kinds_b < 4), radii[kinds_a] + radii[kinds_b], 0)
    return np.maximum(threshold, typed)


def _local_nonbonded(atoms: MasterAtoms, *, tail_topk: int | None = None) -> torch.Tensor:
    """Intrachain restraint with unchanged topology, optionally a top-K mean.

    The default retains the original sum divided by ASU chain length. The
    optional tail uses unique unordered pairs, unlike directed periodic pairs.
    This still excludes graph distances <=3; it is not a calibrated 1-4 term.
    """
    if tail_topk is not None and (type(tail_topk) is not int or tail_topk <= 0):
        raise ValueError("tail_topk must be a positive integer")
    xyz = atoms.xyz
    pairs = cKDTree(xyz.detach().double().cpu().numpy()).query_pairs(3.23, output_type="ndarray")
    lookup = {(int(r), int(k)): i for i, (r, k) in enumerate(zip(atoms.residue, atoms.kind, strict=True))}
    graph = [set() for _ in range(len(xyz))]
    for (r, k), i in lookup.items():
        adjacent = []
        for a, b in ((0, 1), (1, 2), (2, 3), (1, 4)):
            if k == a:
                adjacent.append((r, b))
            if k == b:
                adjacent.append((r, a))
        if k == 2:
            adjacent.append((r + 1, 0))
        if k == 0:
            adjacent.append((r - 1, 2))
        graph[i].update(lookup[a] for a in adjacent if a in lookup)
    exclusions = []
    for i in range(len(xyz)):
        visited, frontier = {i}, {i}
        for _ in range(3):
            frontier = {b for a in frontier for b in graph[a]} - visited
            visited.update(frontier)
        exclusions.append(visited)
    pairs = np.asarray([(i, j) for i, j in pairs if j not in exclusions[i]], dtype=int).reshape(-1, 2)
    if not len(pairs):
        return xyz.sum() * 0
    i, j = pairs.T
    d = torch.linalg.vector_norm(xyz[i] - xyz[j], dim=-1)
    threshold = torch.as_tensor(_thresholds(atoms.kind[i], atoms.kind[j]), device=d.device, dtype=d.dtype)
    if tail_topk is not None:
        return _topk_mean(torch.relu(threshold - d).square(), tail_topk)
    return torch.relu(threshold - d).square().sum() / len(atoms.sequence)


def local_geometry(decoded: Mapping[str, torch.Tensor], spec: CrystalSpec, atoms: MasterAtoms) -> torch.Tensor:
    """Soft bond/angle/peptide-planarity/chirality restraints plus local clashes.

    Tolerances are optimization choices, NOT replacements for Backbone Sanity
    acceptance criteria. Gly has no CB; cis and trans peptide planes are allowed.
    """
    p = decoded["atom37_coords"][0, : spec.chain_length]
    n, ca, c, o = p[:, 0], p[:, 1], p[:, 2], p[:, 4]
    zero = atoms.xyz.sum() * 0
    terms = []
    for left, right, target in ((n, ca, 1.46), (ca, c, 1.53), (c, o, 1.24), (c[:-1], n[1:], 1.33)):
        distance = torch.linalg.vector_norm(left - right, dim=-1)
        terms.append(torch.relu((distance - target).abs() - 0.08).square().mean())
    for a, b, d, target in (
        (n, ca, c, 111),
        (ca, c, o, 120),
        (ca[:-1], c[:-1], n[1:], 116),
        (c[:-1], n[1:], ca[1:], 122),
    ):
        u, v = F.normalize(a - b, dim=-1), F.normalize(d - b, dim=-1)
        cosine = (u * v).sum(-1)
        low, high = np.cos(np.deg2rad(target + 20)), np.cos(np.deg2rad(target - 20))
        terms.append((torch.relu(low - cosine).square() + torch.relu(cosine - high).square()).mean())
    b0, b1, b2 = c[:-1] - ca[:-1], n[1:] - c[:-1], ca[1:] - n[1:]
    plane1 = F.normalize(torch.linalg.cross(b0, b1), dim=-1)
    plane2 = F.normalize(torch.linalg.cross(b1, b2), dim=-1)
    terms.append(torch.linalg.cross(plane1, plane2).square().sum(-1).mean())
    cb_present = atoms.mask[:, 4]
    if bool(cb_present.any()):
        u = F.normalize(n[cb_present] - ca[cb_present], dim=-1)
        v = F.normalize(c[cb_present] - ca[cb_present], dim=-1)
        w = F.normalize(p[cb_present, 3] - ca[cb_present], dim=-1)
        handedness = (torch.linalg.cross(u, v) * w).sum(-1)
        terms.append(torch.relu(0.05 - handedness).square().mean())
    return sum(terms, zero) + _local_nonbonded(atoms)


def _topk_mean(values: torch.Tensor, count: int) -> torch.Tensor:
    """Mean of the largest min(count, N) values, including any zero entries."""
    return values.topk(min(count, values.numel())).values.mean()


def bond_tail_loss(decoded: Mapping[str, torch.Tensor], spec: CrystalSpec, count: int) -> torch.Tensor:
    """Worst ASU backbone bond violations, using the existing soft tolerances.

    Pool all four bond families before selecting; no sequence-context bonds or
    other side chains enter this term. This is a restraint, not a QC threshold.
    """
    p = decoded["atom37_coords"][0, : spec.chain_length]
    n, ca, c, o = p[:, 0], p[:, 1], p[:, 2], p[:, 4]
    violations = []
    for left, right, target in ((n, ca, 1.46), (ca, c, 1.53), (c, o, 1.24), (c[:-1], n[1:], 1.33)):
        distance = torch.linalg.vector_norm(left - right, dim=-1)
        violations.append(torch.relu((distance - target).abs() - 0.08).square())
    return _topk_mean(torch.cat(violations), count)


def geometry_repair_loss(
    decoded: Mapping[str, torch.Tensor], spec: CrystalSpec, count: int, *, pooling: str = "grouped"
) -> torch.Tensor:
    """Worst normalized master bond/angle/plane/chirality interval errors.

    This optional term includes O-C-N and oxygen-inclusive carbonyl planarity.
    It supplements, rather than redefines, the original local geometry loss.
    The declared scales are optimizer choices, not independent QC thresholds.
    """
    from .chemistry import measure_master_geometry

    geometry = measure_master_geometry(decoded, chain_length=spec.chain_length, gly_index=spec.gly_index)
    if pooling == "pooled":
        return _topk_mean(torch.cat([series.penalty for series in geometry.families.values()]), count)
    if pooling != "grouped":
        raise ValueError("geometry_repair_pooling must be 'grouped' or 'pooled'")
    # A large bond deficit must not remove every angle/plane/chirality term
    # from the gradient. Equal group weights are explicit modeling choices.
    groups = {}
    for series in geometry.families.values():
        if series.penalty.numel():
            groups.setdefault(series.group, []).append(series.penalty)
    return sum(
        (_topk_mean(torch.cat(values), count) for values in groups.values()),
        decoded["atom37_coords"][0, : spec.chain_length, 1].sum() * 0,
    )


class CrystalObjective:
    """One scalar evaluated on one physical master and its exact neighbours."""

    def __init__(
        self,
        spec: CrystalSpec,
        density: DensityField | None = None,
        weights: Mapping[str, float] | None = None,
        *,
        tail_topk: int = 16,
        intrachain_tail_topk: int = 1,
        periodic_repulsion_margin_A: float = 0.0,
        geometry_repair_pooling: str = "grouped",
    ):
        self.spec, self.density = spec, density
        if type(tail_topk) is not int or tail_topk <= 0:
            raise ValueError("tail_topk must be a positive integer")
        self.tail_topk = tail_topk
        if type(intrachain_tail_topk) is not int or intrachain_tail_topk <= 0:
            raise ValueError("intrachain_tail_topk must be a positive integer")
        self.intrachain_tail_topk = intrachain_tail_topk
        if (
            isinstance(periodic_repulsion_margin_A, bool)
            or not isinstance(periodic_repulsion_margin_A, Real)
            or not np.isfinite(periodic_repulsion_margin_A)
            or periodic_repulsion_margin_A < 0
        ):
            raise ValueError("periodic_repulsion_margin_A must be a finite nonnegative number")
        self.periodic_repulsion_margin_A = float(periodic_repulsion_margin_A)
        if geometry_repair_pooling not in ("grouped", "pooled"):
            raise ValueError("geometry_repair_pooling must be 'grouped' or 'pooled'")
        self.geometry_repair_pooling = geometry_repair_pooling
        self.weights = {
            "density": 1.0,
            "repulsion": 1.0,
            "contact": 0.1,
            "local_geometry": 1.0,
            "repulsion_tail": 0.0,
            "bond_tail": 0.0,
            "geometry_repair": 0.0,
            "intrachain_repulsion_tail": 0.0,
        }
        if weights is not None:
            if set(weights) - set(self.weights):
                raise ValueError("Unknown crystal objective weight")
            self.weights.update(weights)
        if any(not np.isfinite(w) or w < 0 for w in self.weights.values()):
            raise ValueError("Objective weights must be finite and nonnegative")

    def __call__(
        self, state: Mapping[str, torch.Tensor], decoded: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return self._precision_evaluate(state, decoded, return_parts=False)

    def component_losses(
        self, state: Mapping[str, torch.Tensor], decoded: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
        """Expose unweighted differentiable terms from the same physical evaluation.

        The ordinary call retains its two-value contract. This opt-in interface
        does not decode again and does not change the scalar used for acceptance.
        """
        return self._precision_evaluate(state, decoded, return_parts=True)

    def _precision_evaluate(
        self, state: Mapping[str, torch.Tensor], decoded: Mapping[str, torch.Tensor], *, return_parts: bool
    ) -> tuple[torch.Tensor, dict[str, float]] | tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
        # Crystal geometry must not be rounded by an enclosing BF16 AMP context.
        with torch.autocast(device_type=decoded["atom37_coords"].device.type, enabled=False):
            decoded = dict(decoded)
            if decoded["atom37_coords"].dtype in (torch.float16, torch.bfloat16):
                decoded["atom37_coords"] = decoded["atom37_coords"].float()
            return self._evaluate(state, decoded, return_parts=return_parts)

    def _evaluate(
        self, state: Mapping[str, torch.Tensor], decoded: Mapping[str, torch.Tensor], *, return_parts: bool = False
    ) -> tuple[torch.Tensor, dict[str, float]] | tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
        atoms = self.spec.master_atoms(decoded)
        xyz = atoms.xyz
        zero = xyz.sum() * 0
        repulsion, count, worst = zero, 0, 0.0
        clearance_count, clearance_worst = 0, 0.0
        tail_pairs = []
        for pairs in self.spec.periodic_pairs(xyz, 3.23 + self.periodic_repulsion_margin_A):
            distance = pair_distances(xyz, pairs)
            threshold = torch.as_tensor(
                _thresholds(atoms.kind[pairs.i], atoms.kind[pairs.j]), device=xyz.device, dtype=xyz.dtype
            )
            overlap = torch.relu(threshold - distance)
            penalty = overlap
            if self.periodic_repulsion_margin_A:
                penalty = torch.relu(threshold + self.periodic_repulsion_margin_A - distance)
                clearance_count += int((penalty.detach() > 0).sum())
                clearance_worst = max(clearance_worst, float(penalty.detach().max()))
            repulsion = repulsion + penalty.square().sum() / self.spec.chain_length
            if self.weights["repulsion_tail"]:
                # Per-image top K suffices for the global top K, keeping memory
                # bounded without changing the directed periodic-pair convention.
                tail_pairs.append(penalty.square().topk(min(self.tail_topk, len(penalty))).values)
            count += int((overlap.detach() > 0).sum())
            worst = max(worst, float(overlap.detach().max()))
        contact = zero
        # Backbone N/CA/C/O, real residues on both sides. A contact at zero distance
        # cannot itself be considered valid: periodic repulsion remains separate.
        nco = atoms.kind < 4
        x = xyz[nco]
        residue = atoms.residue[nco]
        for op in self.spec.contacts:
            r = torch.as_tensor(op[:3, :3], device=xyz.device, dtype=xyz.dtype)
            t = torch.as_tensor(op[:3, 3], device=xyz.device, dtype=xyz.dtype)
            distances = torch.cdist(x, x @ r.T + t)
            closest = distances.flatten().topk(min(5, distances.numel()), largest=False).values
            left = torch.stack([distances[residue == ri].min() for ri in range(self.spec.chain_length)])
            right = torch.stack([distances[:, residue == ri].min() for ri in range(self.spec.chain_length)])
            selected = [
                closest,
                left.topk(min(3, len(left)), largest=False).values,
                right.topk(min(3, len(right)), largest=False).values,
            ]
            contact = contact + sum(torch.relu(d - 4.5).square().mean() for d in selected) / (
                3 * len(self.spec.contacts)
            )
        ca_world = xyz[atoms.kind == 1]
        density = zero if self.density is None else self.density.energy(ca_world)
        local = local_geometry(decoded, self.spec, atoms)
        parts = {"density": density, "repulsion": repulsion, "contact": contact, "local_geometry": local}
        # Disabled terms do not alter the old scalar arithmetic or add decoder calls.
        if self.weights["repulsion_tail"]:
            parts["repulsion_tail"] = _topk_mean(torch.cat(tail_pairs), self.tail_topk) if tail_pairs else zero
        if self.weights["bond_tail"]:
            parts["bond_tail"] = bond_tail_loss(decoded, self.spec, self.tail_topk)
        if self.weights["geometry_repair"]:
            parts["geometry_repair"] = geometry_repair_loss(
                decoded, self.spec, self.tail_topk, pooling=self.geometry_repair_pooling
            )
        if self.weights["intrachain_repulsion_tail"]:
            parts["intrachain_repulsion_tail"] = _local_nonbonded(atoms, tail_topk=self.intrachain_tail_topk)
        total = sum((self.weights[k] * v for k, v in parts.items()), zero)
        info = {
            "total_loss": float(total.detach()),
            "density_loss": float(density.detach()),
            "periodic_repulsion_loss": float(repulsion.detach()),
            "contact_loss": float(contact.detach()),
            "local_geometry_loss": float(local.detach()),
            "directed_periodic_clashes": count,
            "worst_periodic_overlap_A": worst,
        }
        for name in ("repulsion_tail", "bond_tail", "geometry_repair", "intrachain_repulsion_tail"):
            if name in parts:
                info[name + "_loss"] = float(parts[name].detach())
        if self.periodic_repulsion_margin_A:
            info["directed_periodic_clearance_violations"] = clearance_count
            info["worst_periodic_clearance_deficit_A"] = clearance_worst
        return (total, info, parts) if return_parts else (total, info)
