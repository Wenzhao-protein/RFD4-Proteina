"""Independent distance/topology and derivative checks for an optional ASU tail."""

from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest
import torch
from test_crystal_objective import _fixture

from rfproteina.guidance.crystal.geometry import MasterAtoms
from rfproteina.guidance.crystal.objective import CrystalObjective, _local_nonbonded


def _sparse(xyz, residue, kind, length=200):
    return MasterAtoms(
        xyz=torch.tensor(xyz, dtype=torch.float64, requires_grad=True),
        residue=np.asarray(residue),
        kind=np.asarray(kind),
        mask=torch.ones((length, 37), dtype=torch.bool),
        sequence=torch.zeros(length, dtype=torch.long),
    )


def _oracle(atoms, count):
    # An independent closed-form path length on the N-CA-C polymer spine.
    # O branches from C; CB branches from CA. No BFS or KD tree is used.
    spine_offset, branch_depth = [0, 1, 2, 2, 1], [0, 0, 0, 1, 1]
    radii = [1.265, 1.575, 1.615, 0.945]
    values = []
    xyz = atoms.xyz.detach().numpy()
    for i, j in combinations(range(len(xyz)), 2):
        ri, rj = atoms.residue[[i, j]]
        ki, kj = atoms.kind[[i, j]]
        path = abs(3 * ri + spine_offset[ki] - 3 * rj - spine_offset[kj])
        path += branch_depth[ki] + branch_depth[kj]
        distance = np.linalg.norm(xyz[i] - xyz[j])
        if path <= 3 or distance > 3.23:
            continue
        limit = 2.2
        if ki in (1, 2, 4) and kj in (1, 2, 4):
            limit = max(limit, 3.0)
        if ki < 4 and kj < 4:
            limit = max(limit, radii[ki] + radii[kj])
        values.append(max(0, limit - distance) ** 2)
    return np.mean(sorted(values, reverse=True)[:count]) if values else 0.0


def test_sparse_clash_is_not_diluted_by_unrelated_chain_length():
    atoms = _sparse([[0, 0, 0], [2.5, 0, 0]], [0, 5], [1, 1], length=20)
    assert float(_local_nonbonded(atoms).detach()) == pytest.approx(0.65**2 / 20)
    assert float(_local_nonbonded(atoms, tail_topk=16).detach()) == pytest.approx(0.65**2)
    atoms.sequence = torch.zeros(200, dtype=torch.long)
    assert float(_local_nonbonded(atoms).detach()) == pytest.approx(0.65**2 / 200)
    assert float(_local_nonbonded(atoms, tail_topk=16).detach()) == pytest.approx(0.65**2)


@pytest.mark.parametrize("count", [1, 2, 16])
def test_topk_means_unique_pairs_and_retains_zero_candidate_penalties(count):
    atoms = _sparse(
        [[0, 0, 0], [2.5, 0, 0], [20, 0, 0], [22.9, 0, 0], [40, 0, 0], [43.2, 0, 0]],
        [0, 5, 10, 15, 20, 25],
        [1] * 6,
    )
    expected = np.mean(sorted([0.65**2, 0.25**2, 0.0], reverse=True)[:count])
    assert float(_local_nonbonded(atoms, tail_topk=count).detach()) == pytest.approx(expected)


def test_existing_one_four_exclusion_is_preserved_even_for_a_short_cb_n_pair():
    atoms = _sparse([[0, 0, 0], [0, 1.5, 0], [1.5, 1.5, 0], [2.26, 0, 0]], [0, 0, 0, 1], [4, 1, 2, 0])
    loss = _local_nonbonded(atoms, tail_topk=16)
    assert float(loss.detach()) == 0
    assert torch.equal(torch.autograd.grad(loss, atoms.xyz)[0], torch.zeros_like(atoms.xyz))


@pytest.mark.parametrize("count", [1, 3, 16])
def test_full_asu_tail_matches_independent_spine_topology_oracle(count):
    spec, decoded = _fixture(contacts=False)
    decoded["atom37_coords"][0, 2] -= torch.tensor([5.3, 0.1, 0.4])
    atoms = spec.master_atoms(decoded)
    expected = _oracle(atoms, count)
    assert expected > 0
    assert float(_local_nonbonded(atoms, tail_topk=count).detach()) == pytest.approx(expected, abs=1e-12)


def _tail_objective(spec, weight=1):
    weights = {
        "density": 0,
        "repulsion": 0,
        "contact": 0,
        "local_geometry": 0,
        "repulsion_tail": 0,
        "bond_tail": 0,
        "geometry_repair": 0,
        "intrachain_repulsion_tail": weight,
    }
    return CrystalObjective(spec, weights=weights, intrachain_tail_topk=3)


def test_real_atom_scope_and_context_exclusion_with_independent_finite_differences():
    spec, decoded = _fixture(contacts=False)
    decoded["atom37_coords"][0, 2] -= torch.tensor([5.3, 0.1, 0.4])
    decoded["atom37_coords"].requires_grad_(True)
    objective = _tail_objective(spec)
    loss, info = objective({}, decoded)
    assert float(loss.detach()) > 0
    assert info["intrachain_repulsion_tail_loss"] == pytest.approx(float(loss.detach()))
    gradient = torch.autograd.grad(loss, decoded["atom37_coords"])[0]
    assert not gradient[0, 3:].any()  # No independently decoded context chain.
    assert not gradient[0, 0, 3].any()  # Gly's supplied CB slot is not an actual atom.
    assert not gradient[0, 2, 3].any()  # Absent non-Gly CB is not invented.
    assert not gradient[..., 5:, :].any()  # All sidechain atoms beyond CB excluded.
    for residue, slot, axis in [(0, 0, 0), (1, 3, 0), (2, 1, 0), (2, 4, 2)]:
        plus, minus = deepcopy(decoded), deepcopy(decoded)
        with torch.no_grad():
            plus["atom37_coords"][0, residue, slot, axis] += 1e-6
            minus["atom37_coords"][0, residue, slot, axis] -= 1e-6
        numeric = (float(objective({}, plus)[0].detach()) - float(objective({}, minus)[0].detach())) / 2e-6
        assert float(gradient[0, residue, slot, axis]) == pytest.approx(numeric, abs=2e-8, rel=1e-6)
    torch.testing.assert_close(gradient.sum((0, 1, 2)), torch.zeros(3, dtype=gradient.dtype), atol=1e-10, rtol=0)


def test_disabled_tail_preserves_scalar_gradient_and_diagnostics_exactly():
    spec, decoded = _fixture()
    decoded["atom37_coords"].requires_grad_(True)
    base, info = CrystalObjective(spec)({}, decoded)
    base_gradient = torch.autograd.grad(base, decoded["atom37_coords"])[0]
    other, other_info = CrystalObjective(spec, weights={"intrachain_repulsion_tail": 0})({}, decoded)
    assert torch.equal(base, other)
    assert torch.equal(base_gradient, torch.autograd.grad(other, decoded["atom37_coords"])[0])
    assert info == other_info and "intrachain_repulsion_tail_loss" not in info


def test_enabled_term_adds_one_neighbor_search_and_no_random_draw(monkeypatch):
    from rfproteina.guidance.crystal import objective as module

    spec, decoded = _fixture()
    real = module._local_nonbonded
    calls = []

    def track(atoms, **kwargs):
        calls.append(kwargs)
        return real(atoms, **kwargs)

    monkeypatch.setattr(module, "_local_nonbonded", track)
    rng = torch.get_rng_state().clone()
    CrystalObjective(spec)({}, decoded)
    assert calls == [{}]
    calls.clear()
    _tail_objective(spec)({}, decoded)
    assert calls == [{}, {"tail_topk": 3}]
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("bad", [0, -1, True, 2.0])
def test_invalid_tail_count_is_rejected(bad):
    atoms = _sparse([[0, 0, 0], [2.5, 0, 0]], [0, 5], [1, 1])
    with pytest.raises(ValueError, match="positive integer"):
        _local_nonbonded(atoms, tail_topk=bad)
    spec, _ = _fixture()
    with pytest.raises(ValueError, match="intrachain_tail_topk must be a positive integer"):
        CrystalObjective(spec, intrachain_tail_topk=bad)


@pytest.mark.parametrize("other_count", [1, 7, 16])
def test_default_asu_worst_pair_is_independent_of_other_tail_pooling(other_count):
    spec, decoded = _fixture(contacts=False)
    decoded["atom37_coords"][0, 2] -= torch.tensor([5.3, 0.1, 0.4])
    expected = _oracle(spec.master_atoms(decoded), 1)
    objective = CrystalObjective(spec, weights={"intrachain_repulsion_tail": 1}, tail_topk=other_count)
    _, info = objective({}, decoded)
    assert expected > 0
    assert info["intrachain_repulsion_tail_loss"] == pytest.approx(expected, abs=1e-12)


def test_no_neighbor_returns_a_differentiable_zero():
    atoms = _sparse([[0, 0, 0], [20, 0, 0]], [0, 5], [1, 1])
    loss = _local_nonbonded(atoms, tail_topk=16)
    assert float(loss.detach()) == 0
    assert torch.equal(torch.autograd.grad(loss, atoms.xyz)[0], torch.zeros_like(atoms.xyz))
