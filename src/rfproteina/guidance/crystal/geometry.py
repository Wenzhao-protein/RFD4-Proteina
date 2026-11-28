"""Differentiable affine copies and complete finite-range periodic neighbours.

All external geometry is in Angstrom. Cell basis vectors are COLUMNS. Fractional
operators describe a full unit cell; conditioning frames are Cartesian operators,
including lattice translations. A finite set of frames is not the full crystal.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from rfproteina.encoding import RESIDUES_BY_TOKEN_TYPE, UNIFIED_ATOM37_ENCODING

# Public atom37 order: N, CA, C, CB, O. The scoring order below is N, CA, C, O, CB.
SCOPED_SLOTS = (0, 1, 2, 4, 3)
GLY_INDEX = int(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"])
CANONICAL_INDICES = tuple(
    int(UNIFIED_ATOM37_ENCODING.token_to_idx[name]) for name in RESIDUES_BY_TOKEN_TYPE["aa"] if name != "UNK"
)


@dataclass
class MasterAtoms:
    xyz: torch.Tensor
    residue: np.ndarray
    kind: np.ndarray
    mask: torch.Tensor
    sequence: torch.Tensor


@dataclass
class PeriodicPairs:
    i: np.ndarray
    j: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    op_index: int
    shift: tuple[int, int, int]


def _affines(value: Any, name: str) -> np.ndarray:
    arr = np.array(value, dtype=np.float64, copy=True)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4) or not len(arr) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a nonempty finite [N,4,4] array")
    if not np.allclose(arr[:, 3], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError(f"{name} has invalid homogeneous rows")
    return arr


def _proper(rotation: np.ndarray) -> bool:
    return np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0) and np.isclose(
        np.linalg.det(rotation), 1, atol=1e-6, rtol=0
    )


class CrystalSpec:
    """Validated geometry for contiguous equal-length protein chains.

    The identity frame must be first. ``anchor_A`` fixes the master CA centroid
    in the crystal. ``tie_ca`` uses a globally centered conditioning shell; the
    decoder is mapped back using its actual master CA centroid.
    """

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> CrystalSpec:
        known = {"chain_length", "cell_A", "operators_fractional", "frames_A", "anchor_A", "gly_index", "contacts_A"}
        unknown = set(config) - known
        if unknown:
            raise ValueError(f"Unknown crystal geometry keys: {sorted(unknown)}")
        return cls(**dict(config))

    def __init__(
        self,
        chain_length: int,
        cell_A: Any,
        operators_fractional: Any,
        frames_A: Any,
        anchor_A: Any,
        gly_index: int | None = None,
        contacts_A: Any = None,
    ):
        if isinstance(chain_length, bool) or int(chain_length) != chain_length or chain_length < 2:
            raise ValueError("chain_length must be an integer >= 2")
        self.chain_length = int(chain_length)
        self.cell = np.array(cell_A, dtype=np.float64, copy=True)
        if self.cell.shape != (3, 3) or not np.isfinite(self.cell).all() or np.linalg.det(self.cell) <= 1e-8:
            raise ValueError("cell_A must be a finite right-handed nonsingular column basis")
        self.inverse_cell = np.linalg.inv(self.cell)
        self.anchor = np.array(anchor_A, dtype=np.float64, copy=True)
        if self.anchor.shape != (3,) or not np.isfinite(self.anchor).all():
            raise ValueError("anchor_A must contain three finite coordinates")
        if gly_index is not None and gly_index != GLY_INDEX:
            raise ValueError("gly_index must match RFD4's checkpoint vocabulary")
        self.gly_index = GLY_INDEX
        self.operators = _affines(operators_fractional, "operators_fractional")
        self.frames = _affines(frames_A, "frames_A")
        self.frame_count = len(self.frames)
        self.token_count = self.chain_length * self.frame_count
        if not np.allclose(self.frames[0], np.eye(4), atol=1e-8, rtol=0):
            raise ValueError("The first conditioning frame must be identity")
        if not self._fractional_member(np.eye(4)):
            raise ValueError("The space-group operator list must contain identity")
        # A complete group modulo integer translations, including centering.
        for k, op in enumerate(self.operators):
            if not np.allclose(op[:3, :3], np.rint(op[:3, :3]), atol=1e-7, rtol=0):
                raise ValueError("Fractional rotations must preserve the integer lattice")
            cart_r = self.cell @ op[:3, :3] @ self.inverse_cell
            if not _proper(cart_r):
                raise ValueError("Operators must be proper isometries of the specified cell")
            if any(self._same_fractional(op, old) for old in self.operators[:k]):
                raise ValueError("Duplicate space-group operators modulo lattice translation")
            if any(not self._fractional_member(op @ other) for other in self.operators):
                raise ValueError("operators_fractional is not closed modulo lattice translations")
        self.cartesian_operators = np.array([self._cartesian(op) for op in self.operators])
        for k, frame in enumerate(self.frames):
            self._validate_cartesian_member(frame)
            if any(np.allclose(frame, old, atol=1e-7, rtol=0) for old in self.frames[:k]):
                raise ValueError("Duplicate conditioning frames")
        self.contacts = (
            np.empty((0, 4, 4)) if contacts_A is None or len(contacts_A) == 0 else _affines(contacts_A, "contacts_A")
        )
        for contact in self.contacts:
            self._validate_cartesian_member(contact)
            if np.allclose(contact, np.eye(4), atol=1e-7, rtol=0):
                raise ValueError("A contact cannot be the identity operation")

    @staticmethod
    def _same_fractional(a: np.ndarray, b: np.ndarray) -> bool:
        delta = a[:3, 3] - b[:3, 3]
        return np.allclose(a[:3, :3], b[:3, :3], atol=1e-7, rtol=0) and np.allclose(
            delta, np.rint(delta), atol=1e-7, rtol=0
        )

    def _fractional_member(self, op: np.ndarray) -> bool:
        return any(self._same_fractional(op, old) for old in self.operators)

    def _cartesian(self, op: np.ndarray) -> np.ndarray:
        result = np.eye(4)
        result[:3, :3] = self.cell @ op[:3, :3] @ self.inverse_cell
        result[:3, 3] = self.cell @ op[:3, 3]
        return result

    def _validate_cartesian_member(self, op: np.ndarray) -> None:
        if not _proper(op[:3, :3]):
            raise ValueError("Cartesian frame rotation is not a proper rotation")
        frac = np.eye(4)
        frac[:3, :3] = self.inverse_cell @ op[:3, :3] @ self.cell
        frac[:3, 3] = self.inverse_cell @ op[:3, 3]
        if not self._fractional_member(frac):
            raise ValueError("Cartesian frame/contact is not in the specified space group and lattice")

    def expand_atoms(self, master_world: torch.Tensor) -> torch.Tensor:
        """Exact copies with both the master and every mate on the autograd tape."""
        with torch.autocast(device_type=master_world.device.type, enabled=False):
            if master_world.dtype in (torch.float16, torch.bfloat16):
                master_world = master_world.float()
            ops = torch.as_tensor(self.frames, device=master_world.device, dtype=master_world.dtype)
            return torch.einsum("fij,...j->f...i", ops[:, :3, :3], master_world) + ops[:, :3, 3].reshape(
                (self.frame_count,) + (1,) * (master_world.ndim - 1) + (3,)
            )

    def tie_ca(self, master_nm: torch.Tensor) -> torch.Tensor:
        if master_nm.shape != (self.chain_length, 3) or not torch.isfinite(master_nm).all():
            raise ValueError("master CA must be finite [chain_length,3] in nm")
        with torch.autocast(device_type=master_nm.device.type, enabled=False):
            if master_nm.dtype in (torch.float16, torch.bfloat16):
                master_nm = master_nm.float()
            anchor = torch.as_tensor(self.anchor, device=master_nm.device, dtype=master_nm.dtype)
            master_world = (master_nm - master_nm.mean(0, keepdim=True)) * 10 + anchor
            copies = self.expand_atoms(master_world).reshape(1, self.token_count, 3)
            return (copies - copies.mean(1, keepdim=True)) / 10

    def consensus_master_ca(self, ca_nm: torch.Tensor) -> torch.Tensor:
        """Least-squares master from all clean-prediction frames, in centered nm.

        In the ``tie_ca`` gauge, a frame is ``R_f u_l + b_f``, where the
        residue mean of ``u`` is zero and ``b_f`` is its anchored frame center
        minus the full-shell center. Inverse-transforming every frame and
        averaging gives the equal-weight least-squares estimate of ``u``.
        This is a clean-coordinate projection, not a noise initialization rule.
        """
        if (
            ca_nm.shape != (1, self.token_count, 3)
            or not ca_nm.is_floating_point()
            or not bool(torch.isfinite(ca_nm).all())
        ):
            raise ValueError("Consensus CA input must be finite floating [1,frame_count*chain_length,3] in nm")
        with torch.autocast(device_type=ca_nm.device.type, enabled=False):
            if ca_nm.dtype in (torch.float16, torch.bfloat16):
                ca_nm = ca_nm.float()
            ops = torch.as_tensor(self.frames, device=ca_nm.device, dtype=ca_nm.dtype)
            anchor = torch.as_tensor(self.anchor, device=ca_nm.device, dtype=ca_nm.dtype)
            centers = torch.einsum("fij,j->fi", ops[:, :3, :3], anchor) + ops[:, :3, 3]
            offsets_nm = (centers - centers.mean(0, keepdim=True)) / 10
            local = ca_nm.reshape(self.frame_count, self.chain_length, 3) - offsets_nm[:, None, :]
            master = torch.einsum("fij,fli->flj", ops[:, :3, :3], local).mean(0)
            master = master - master.mean(0, keepdim=True)
            if not bool(torch.isfinite(master).all()):
                raise ValueError("Consensus CA projection produced nonfinite coordinates")
            return master

    def master_atoms(self, decoded: Mapping[str, torch.Tensor]) -> MasterAtoms:
        co = decoded["atom37_coords"]
        mask = decoded["atom_mask"].bool()
        seq = decoded["residue_type"]
        if co.shape != (1, self.token_count, 37, 3) or mask.shape != co.shape[:-1]:
            raise ValueError("Decoder atom37/mask shape disagrees with the exact token contract")
        if (
            seq.shape != (1, self.token_count)
            or decoded["padding_mask"].shape != (1, self.token_count)
            or not bool(decoded["padding_mask"].all())
        ):
            raise ValueError("Only complete, unpadded protein frames are supported")
        length = self.chain_length
        scoped = mask[0, :length, list(SCOPED_SLOTS)].clone()
        if not bool(scoped[:, :4].all()):
            raise ValueError("Master ASU is missing actual backbone atoms")
        sequence = seq[0, :length]
        canonical = torch.as_tensor(CANONICAL_INDICES, device=sequence.device, dtype=sequence.dtype)
        if not bool(torch.isin(sequence, canonical).all()):
            raise ValueError("Only canonical protein residues are supported")
        scoped[:, 4] &= sequence != self.gly_index
        points = co[0, :length, list(SCOPED_SLOTS)]
        center = co[0, :length, 1].mean(0)
        anchor = torch.as_tensor(self.anchor, device=co.device, dtype=co.dtype)
        world = points - center + anchor
        residue, kind = torch.where(scoped)
        xyz = world[residue, kind]
        if not bool(torch.isfinite(xyz).all()):
            raise ValueError("Nonfinite present backbone/CB atoms")
        return MasterAtoms(xyz, residue.cpu().numpy(), kind.cpu().numpy(), scoped, sequence)

    def periodic_pairs(
        self, xyz_A: torch.Tensor | np.ndarray, cutoff_A: float, max_images: int = 20000
    ) -> list[PeriodicPairs]:
        """All directed pairs within cutoff, excluding the identical ASU only.

        Reciprocal support bounds are valid for skew cells and coordinates
        outside the first cell. No truncation to the conditioning frame count.
        Detached neighbour selection; distances are differentiated by callers.
        """
        xyz = xyz_A.detach().double().cpu().numpy() if torch.is_tensor(xyz_A) else np.asarray(xyz_A, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("Expected nonempty finite atom coordinates")
        if not np.isfinite(cutoff_A) or cutoff_A <= 0 or max_images < 1:
            raise ValueError("Positive finite cutoff and image budget required")
        frac_x = xyz @ self.inverse_cell.T
        margin = cutoff_A * np.linalg.norm(self.inverse_cell, axis=1)
        tree = cKDTree(xyz)
        rows = []
        images = 0
        for oi, op in enumerate(self.cartesian_operators):
            rotated = xyz @ op[:3, :3].T + op[:3, 3]
            frac_y = rotated @ self.inverse_cell.T
            low = np.ceil(frac_x.min(0) - frac_y.max(0) - margin - 1e-9).astype(int)
            high = np.floor(frac_x.max(0) - frac_y.min(0) + margin + 1e-9).astype(int)
            count = int(np.prod(np.maximum(0, high - low + 1), dtype=object))
            images += count
            if images > max_images:
                raise ValueError("Complete periodic neighbour enumeration exceeds max_images; refusing truncation")
            for shift in product(*(range(int(a), int(b) + 1) for a, b in zip(low, high, strict=True))):
                tr = op[:3, 3] + self.cell @ np.asarray(shift)
                if np.allclose(op[:3, :3], np.eye(3), atol=1e-8, rtol=0) and np.linalg.norm(tr) < 1e-8:
                    continue
                neighbours = tree.query_ball_tree(cKDTree(xyz @ op[:3, :3].T + tr), cutoff_A)
                ii, jj = [], []
                for i, js in enumerate(neighbours):
                    ii.extend([i] * len(js))
                    jj.extend(js)
                if ii:
                    rows.append(
                        PeriodicPairs(
                            np.asarray(ii, dtype=np.int64), np.asarray(jj, dtype=np.int64), op[:3, :3], tr, oi, shift
                        )
                    )
        return rows


def pair_distances(xyz: torch.Tensor, pairs: PeriodicPairs) -> torch.Tensor:
    """Differentiate BOTH ends of a same-master periodic pair."""
    with torch.autocast(device_type=xyz.device.type, enabled=False):
        if xyz.dtype in (torch.float16, torch.bfloat16):
            xyz = xyz.float()
        r = torch.as_tensor(pairs.rotation, device=xyz.device, dtype=xyz.dtype)
        t = torch.as_tensor(pairs.translation, device=xyz.device, dtype=xyz.dtype)
        i = torch.as_tensor(pairs.i, device=xyz.device)
        j = torch.as_tensor(pairs.j, device=xyz.device)
        return torch.linalg.vector_norm(xyz[i] - (xyz[j] @ r.T + t), dim=-1)
