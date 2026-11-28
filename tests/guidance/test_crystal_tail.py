"""Optional worst-defect restraints; frozen QC is deliberately not involved."""

import copy
import itertools

import numpy as np
import pytest
import torch
from test_crystal_objective import _fixture

from rfproteina.guidance.crystal.objective import CrystalObjective, bond_tail_loss


def _weights(**extra):
    return dict(density=0.0, repulsion=0.0, contact=0.0, local_geometry=0.0, **extra)


@pytest.mark.parametrize("bad", [True, 0, -1, 1.5, "16"])
def test_invalid_tail_topk(bad):
    spec, _ = _fixture()
    with pytest.raises(ValueError, match="tail_topk"):
        CrystalObjective(spec, tail_topk=bad)


def test_disabled_tail_preserves_exact_old_value_gradient_and_diagnostics():
    spec, decoded = _fixture()
    decoded["atom37_coords"].requires_grad_()
    old = CrystalObjective(spec)
    explicit = CrystalObjective(spec, weights={"repulsion_tail": 0, "bond_tail": 0}, tail_topk=1)
    a, info_a = old({}, decoded)
    b, info_b = explicit({}, decoded)
    assert torch.equal(a, b) and info_a == info_b
    assert torch.equal(
        torch.autograd.grad(a, decoded["atom37_coords"])[0],
        torch.autograd.grad(b, decoded["atom37_coords"])[0],
    )


def test_bond_tail_matches_explicit_bond_list_and_ignores_other_frames():
    spec, decoded = _fixture()
    xyz = decoded["atom37_coords"].requires_grad_()
    p = xyz.detach().numpy()[0, :3]
    squared = []
    for i in range(3):
        for a, b, length in [(0, 1, 1.46), (1, 2, 1.53), (2, 4, 1.24)]:
            squared.append(max(0, abs(np.linalg.norm(p[i, a] - p[i, b]) - length) - 0.08) ** 2)
        if i < 2:
            squared.append(max(0, abs(np.linalg.norm(p[i, 2] - p[i + 1, 0]) - 1.33) - 0.08) ** 2)
    loss = bond_tail_loss(decoded, spec, 2)
    assert loss.item() == pytest.approx(np.mean(sorted(squared)[-2:]), abs=1e-12)
    gradient = torch.autograd.grad(loss, xyz)[0]
    assert torch.isfinite(gradient).all() and gradient[0, :3].abs().sum() > 0
    assert gradient[0, 3:].abs().sum() == 0
    assert gradient[:, :, 3].abs().sum() == 0  # CB is not a backbone bond.


def test_periodic_tail_matches_independent_lattice_oracle_and_finite_difference():
    spec, decoded = _fixture(contacts=False)
    decoded["atom37_coords"].requires_grad_()
    atoms = spec.master_atoms(decoded)
    xyz, kinds = atoms.xyz.detach().numpy(), atoms.kind
    values = []
    radii = [1.265, 1.575, 1.615, 0.945]
    for op, shift in itertools.product(spec.operators, itertools.product(range(-1, 2), repeat=3)):
        r = spec.cell @ op[:3, :3] @ np.linalg.inv(spec.cell)
        t = spec.cell @ (op[:3, 3] + shift)
        if np.allclose(r, np.eye(3)) and np.allclose(t, 0):
            continue
        for i, a in enumerate(xyz):
            for j, b in enumerate(xyz):
                distance = np.linalg.norm(a - (r @ b + t))
                if distance > 3.23:
                    continue
                cutoff = 2.2
                if kinds[i] in (1, 2, 4) and kinds[j] in (1, 2, 4):
                    cutoff = max(cutoff, 3.0)
                if kinds[i] < 4 and kinds[j] < 4:
                    cutoff = max(cutoff, radii[kinds[i]] + radii[kinds[j]])
                values.append(max(0, cutoff - distance) ** 2)
    obj = CrystalObjective(spec, weights=_weights(repulsion_tail=1), tail_topk=7)
    loss, info = obj({}, decoded)
    assert loss.item() == pytest.approx(np.mean(sorted(values)[-7:]), abs=1e-12)
    assert info["repulsion_tail_loss"] == loss.item()
    gradient = torch.autograd.grad(loss, decoded["atom37_coords"])[0]
    index = np.unravel_index(int(gradient.abs().argmax()), gradient.shape)
    plus, minus = copy.deepcopy(decoded), copy.deepcopy(decoded)
    for d, sign in [(plus, 1), (minus, -1)]:
        d["atom37_coords"] = d["atom37_coords"].detach().clone()
        d["atom37_coords"][index] += sign * 1e-6
    numeric = (obj({}, plus)[0] - obj({}, minus)[0]) / 2e-6
    assert gradient[index].item() == pytest.approx(numeric.item(), rel=2e-5, abs=1e-7)


def test_unscoped_sidechain_does_not_change_either_tail():
    spec, decoded = _fixture()
    obj = CrystalObjective(spec, weights=_weights(repulsion_tail=2, bond_tail=3))
    before, info = obj({}, decoded)
    moved = copy.deepcopy(decoded)
    moved["atom37_coords"][:, :, 5:] = 0
    moved["atom_mask"][:, :, 5:] = True
    after, after_info = obj({}, moved)
    assert torch.equal(before, after) and info == after_info
