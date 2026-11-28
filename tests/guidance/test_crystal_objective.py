"""Independent synthetic oracles for the joint crystal restraint objective.

No generated structures, model checkpoints, private scripts, or final-QC policy
are required. The restraints are tested as optimization losses, not pass labels.
"""

import copy
import itertools

import numpy as np
import pytest
import torch

from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
from rfproteina.guidance.crystal.geometry import CrystalSpec
from rfproteina.guidance.crystal.objective import CrystalObjective, DensityField, local_geometry


def _fixture(*, contacts=True, anchor=(1.1, 0.3, 0.0)):
    identity = np.eye(4)
    c2 = np.diag([-1.0, -1.0, 1.0, 1.0])
    spec = CrystalSpec.from_dict(
        {
            "chain_length": 3,
            "cell_A": np.diag([30.0, 30.0, 40.0]),
            "operators_fractional": [identity, c2],
            "frames_A": [identity, c2],
            "anchor_A": anchor,
            "contacts_A": [c2] if contacts else [],
        }
    )
    coords = torch.zeros((1, 6, 37, 3), dtype=torch.float64)
    mask = torch.zeros((1, 6, 37), dtype=torch.bool)
    sequence = torch.full((1, 6), int(UNIFIED_ATOM37_ENCODING.token_to_idx["ALA"]), dtype=torch.long)
    for residue in range(6):
        base = np.array([3.6 * residue, 0.35 * residue, -0.1 * residue])
        for slot, offset in [
            (0, [-0.7, 1.2, 0.0]),
            (1, [0.0, 0.0, 0.0]),
            (2, [1.5, 0.0, 0.0]),
            (4, [2.0, 1.1, 0.0]),
            (3, [0.0, 0.0, -1.5]),
        ]:
            coords[0, residue, slot] = torch.as_tensor(base + offset)
            mask[0, residue, slot] = True
    sequence[0, 0] = int(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"])
    mask[0, 2, 3] = False  # An absent non-Gly CB must not be invented.
    return spec, {
        "atom37_coords": coords,
        "atom_mask": mask,
        "residue_type": sequence,
        "padding_mask": torch.ones((1, 6), dtype=torch.bool),
    }


def _weights(only):
    return {key: float(key == only) for key in ["density", "repulsion", "contact", "local_geometry"]}


def _field(*, coverage=0.0):
    # Deliberately anisotropic spacing and translated origin; SDF = world x.
    origin = np.array([-2.0, -6.0, -4.0])
    voxel = np.array([0.5, 2.0, 1.0])
    x = origin[0] + np.arange(13) * voxel[0]
    sdf = np.broadcast_to(x, (9, 7, 13)).copy()
    return DensityField(sdf, origin, voxel, [[0.0, 0.0, 0.0]], clearance_A=0.0, coverage_weight=coverage)


def test_density_trilinear_sampling_matches_analytic_world_coordinate_field():
    field = _field()
    points = torch.tensor([[0.7, -1.2, 0.3], [1.8, 2.1, -0.4]], dtype=torch.float64, requires_grad=True)
    loss = field.energy(points)
    torch.testing.assert_close(loss, points[:, 0].square().mean(), atol=1e-12, rtol=0)
    (gradient,) = torch.autograd.grad(loss, points)
    expected = torch.zeros_like(points)
    expected[:, 0] = points.detach()[:, 0]
    torch.testing.assert_close(gradient, expected, atol=1e-12, rtol=0)


def test_density_chain_rule_has_angstrom_to_nm_factor_ten_not_one_or_hundred():
    field = _field()
    points_nm = torch.tensor([[0.07, -0.12, 0.03], [0.18, 0.21, -0.04]], dtype=torch.float64, requires_grad=True)
    loss = field.energy(points_nm * 10)
    (gradient,) = torch.autograd.grad(loss, points_nm)
    expected = torch.zeros_like(points_nm)
    expected[:, 0] = 100 * points_nm.detach()[:, 0]
    torch.testing.assert_close(loss, (points_nm[:, 0] * 10).square().mean(), atol=1e-12, rtol=0)
    torch.testing.assert_close(gradient, expected, atol=1e-11, rtol=0)


def test_density_world_translation_changes_neither_loss_nor_gradient():
    field = _field(coverage=0.4)
    shift = np.array([8.2, -10.0, 3.5])
    moved = DensityField(
        field.sdf, field.origin + shift, field.voxel, field.targets + shift, clearance_A=0, coverage_weight=0.4
    )
    points = torch.tensor([[0.7, -1.2, 0.3], [1.8, 2.1, -0.4]], dtype=torch.float64, requires_grad=True)
    first = field.energy(points)
    second = moved.energy(points + torch.tensor(shift))
    torch.testing.assert_close(first, second, atol=1e-12, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(first, points)[0], torch.autograd.grad(second, points)[0], atol=1e-12, rtol=0
    )


def test_outside_grid_cannot_escape_by_using_clamped_negative_sdf():
    field = DensityField(-np.ones((3, 3, 3)) * 100, [0, 0, 0], [1, 1, 1], [[1, 1, 1]], clearance_A=0, coverage_weight=0)
    point = torch.tensor([[4.0, 1.0, 1.0]], dtype=torch.float64, requires_grad=True)
    loss = field.energy(point)
    torch.testing.assert_close(loss, point.new_tensor(4.0))
    torch.testing.assert_close(torch.autograd.grad(loss, point)[0], point.new_tensor([[4.0, 0.0, 0.0]]))


def test_coverage_matches_independent_soft_min_oracle_and_finite_difference():
    targets = np.array([[0.2, -0.4, 0.3], [1.1, 0.2, -0.3]])
    values = np.array([[-0.7, 0.1, 0.0], [0.9, -0.2, 0.4], [1.4, 0.5, -0.1]])
    temperature, weight = 0.7, 0.4
    field = DensityField(
        -100 * np.ones((5, 5, 5)),
        [-2, -2, -2],
        1,
        targets,
        clearance_A=0,
        coverage_weight=weight,
        temperature_A2=temperature,
    )

    def oracle(x):
        d2 = np.sum((targets[:, None] - x[None]) ** 2, axis=-1)
        return weight * np.mean(-temperature * np.log(np.exp(-d2 / temperature).mean(axis=1)))

    point = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    loss = field.energy(point)
    assert float(loss.detach()) == pytest.approx(oracle(values), abs=1e-12)
    gradient = torch.autograd.grad(loss, point)[0].numpy()
    numeric = np.zeros_like(values)
    for index in np.ndindex(values.shape):
        plus, minus = values.copy(), values.copy()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        numeric[index] = (oracle(plus) - oracle(minus)) / 2e-6
    np.testing.assert_allclose(gradient, numeric, atol=2e-10, rtol=1e-6)


def test_density_occupancy_npz_has_deterministic_xyz_targets_and_no_rng_use(tmp_path):
    occupancy = np.zeros((4, 5, 6), dtype=np.uint8)
    occupancy[1:3, 2:4, 2:5] = 1
    path = tmp_path / "density.npz"
    origin, voxel = np.array([7, -8, 2]), np.array([0.5, 1.25, 2.0])
    np.savez(path, occupancy=occupancy, origin_A=origin, voxel_A=voxel)
    rng_numpy, rng_torch = np.random.get_state(), torch.get_rng_state().clone()
    first, second = DensityField.from_npz(path), DensityField.from_npz(path)
    expected = origin + np.argwhere(occupancy)[:, ::-1] * voxel
    np.testing.assert_array_equal(first.targets, expected)
    np.testing.assert_array_equal(first.sdf, second.sdf)
    assert np.all(first.sdf[occupancy.astype(bool)] < 0)
    assert np.all(first.sdf[~occupancy.astype(bool)] > 0)
    actual_rng = np.random.get_state()
    assert rng_numpy[0] == actual_rng[0] and rng_numpy[2:] == actual_rng[2:]
    np.testing.assert_array_equal(rng_numpy[1], actual_rng[1])
    assert torch.equal(rng_torch, torch.get_rng_state())


def _repulsion_oracle(spec, decoded):
    """Independent small-box oracle, including the explicit directed convention."""
    atoms = spec.master_atoms(decoded)
    xyz, kinds = atoms.xyz.detach().numpy(), atoms.kind
    radii = [1.265, 1.575, 1.615, 0.945]
    energy, count, worst = 0.0, 0, 0.0
    for fractional in spec.operators:
        rotation = spec.cell @ fractional[:3, :3] @ np.linalg.inv(spec.cell)
        for shift in itertools.product(range(-1, 2), repeat=3):
            translation = spec.cell @ (fractional[:3, 3] + shift)
            if np.allclose(rotation, np.eye(3)) and np.allclose(translation, 0):
                continue
            for i, a in enumerate(xyz):
                for j, b in enumerate(xyz):
                    threshold = 2.2
                    if kinds[i] in (1, 2, 4) and kinds[j] in (1, 2, 4):
                        threshold = max(threshold, 3.0)
                    if kinds[i] < 4 and kinds[j] < 4:
                        threshold = max(threshold, radii[kinds[i]] + radii[kinds[j]])
                    overlap = max(0.0, threshold - np.linalg.norm(a - (rotation @ b + translation)))
                    energy += overlap**2 / spec.chain_length
                    count += overlap > 0
                    worst = max(worst, overlap)
    return energy, count, worst


def test_full_periodic_repulsion_matches_directed_brute_force_energy_and_counts():
    spec, decoded = _fixture()
    energy, info = CrystalObjective(spec, weights=_weights("repulsion"))(None, decoded)
    expected, count, worst = _repulsion_oracle(spec, decoded)
    assert count > 0
    assert float(energy) == pytest.approx(expected, abs=1e-11)
    assert info["directed_periodic_clashes"] == count
    assert info["worst_periodic_overlap_A"] == pytest.approx(worst, abs=1e-12)
    # This is deliberately directed, not silently divided by two as a cell energy.
    assert float(energy) != pytest.approx(expected / 2)


def test_periodic_objective_gradient_matches_fd_with_both_endpoints_and_ca_gauge():
    spec, decoded = _fixture()
    objective = CrystalObjective(spec, weights=_weights("repulsion"))
    decoded["atom37_coords"].requires_grad_(True)
    loss, _ = objective(None, decoded)
    gradient = torch.autograd.grad(loss, decoded["atom37_coords"])[0]
    # Selected N, CA, O and real-CB components: different endpoints and CA gauge.
    for residue, slot, axis in [(0, 0, 0), (1, 1, 0), (2, 4, 1), (1, 3, 2)]:
        plus, minus = copy.deepcopy(decoded), copy.deepcopy(decoded)
        with torch.no_grad():
            plus["atom37_coords"][0, residue, slot, axis] += 1e-6
            minus["atom37_coords"][0, residue, slot, axis] -= 1e-6
        numeric = (float(objective(None, plus)[0].detach()) - float(objective(None, minus)[0].detach())) / 2e-6
        assert float(gradient[0, residue, slot, axis]) == pytest.approx(numeric, abs=2e-8, rel=1e-6)
    torch.testing.assert_close(gradient.sum(dim=(0, 1, 2)), gradient.new_zeros(3), atol=1e-10, rtol=0)
    assert not gradient[0, 3:].any()


def test_overlapping_contact_can_saturate_while_repulsion_still_penalizes_it():
    spec, decoded = _fixture()
    _, info = CrystalObjective(spec)(None, decoded)
    assert info["contact_loss"] == 0.0
    assert info["periodic_repulsion_loss"] > 0
    assert info["directed_periodic_clashes"] > 0
    assert "physical_pass" not in info


def test_contact_includes_ca_and_matches_independent_topk_and_residue_oracle():
    spec, decoded = _fixture(anchor=(7.0, 3.0, 1.0))
    # Pull only the CA positions towards their mate; all four backbone kinds
    # must be used even when excluding CA would produce a different objective.
    decoded["atom37_coords"][0, 1, 1] += torch.tensor([-1.7, 1.0, 0.3])
    atoms = spec.master_atoms(decoded)

    def oracle(include_ca):
        scope = (atoms.kind < 4) & ((atoms.kind != 1) | include_ca)
        x, residues = atoms.xyz.detach().numpy()[scope], atoms.residue[scope]
        operation = spec.contacts[0]
        distances = np.linalg.norm(x[:, None] - (x @ operation[:3, :3].T + operation[:3, 3])[None], axis=-1)
        arrays = [
            np.sort(distances.ravel())[:5],
            np.sort([distances[residues == r].min() for r in range(3)])[:3],
            np.sort([distances[:, residues == r].min() for r in range(3)])[:3],
        ]
        return np.mean([np.mean(np.maximum(a - 4.5, 0) ** 2) for a in arrays])

    value, info = CrystalObjective(spec, weights=_weights("contact"))(None, decoded)
    assert float(value) == pytest.approx(oracle(True), abs=1e-12)
    assert info["contact_loss"] == pytest.approx(oracle(True), abs=1e-12)
    assert abs(oracle(True) - oracle(False)) > 1e-3


def test_combined_objective_is_one_explicit_weighted_sum():
    spec, decoded = _fixture()
    weights = {"density": 1.7, "repulsion": 0.4, "contact": 0.2, "local_geometry": 2.3}
    density = DensityField(np.zeros((20, 20, 20)), [-10, -10, -10], 1, [[0, 0, 0]])
    energy, info = CrystalObjective(spec, density, weights)(None, decoded)
    expected = (
        1.7 * info["density_loss"]
        + 0.4 * info["periodic_repulsion_loss"]
        + 0.2 * info["contact_loss"]
        + 2.3 * info["local_geometry_loss"]
    )
    assert float(energy) == pytest.approx(expected, abs=1e-12)
    assert info["total_loss"] == pytest.approx(expected, abs=1e-12)


def test_non_cb_sidechains_absent_cb_and_gly_cb_do_not_affect_any_loss():
    spec, decoded = _fixture()
    baseline, info = CrystalObjective(spec)(None, decoded)
    changed = copy.deepcopy(decoded)
    changed["atom37_coords"][:, :, 5:] = torch.nan
    changed["atom_mask"][:, :, 5:] = True
    changed["atom37_coords"][0, 0, 3] = torch.nan
    changed["atom37_coords"][0, 2, 3] = torch.nan
    value, changed_info = CrystalObjective(spec)(None, changed)
    assert torch.isfinite(value)
    torch.testing.assert_close(value, baseline)
    assert changed_info == info


def test_actual_non_gly_cb_influences_periodic_loss():
    spec, decoded = _fixture()
    objective = CrystalObjective(spec, weights=_weights("repulsion"))
    baseline = objective(None, decoded)[0]
    changed = copy.deepcopy(decoded)
    changed["atom37_coords"][0, 1, 3] += torch.tensor([0.1, 0.2, 0.3])
    assert abs(float(objective(None, changed)[0] - baseline)) > 1e-5


def test_large_local_bond_break_increases_local_restraint_with_live_gradients():
    spec, decoded = _fixture(contacts=False, anchor=(10.0, 9.0, 8.0))
    objective = CrystalObjective(spec, weights=_weights("local_geometry"))
    baseline = float(objective(None, decoded)[0])
    decoded["atom37_coords"][0, 1, 0, 2] += 20
    decoded["atom37_coords"].requires_grad_(True)
    loss, _ = objective(None, decoded)
    assert float(loss.detach()) > baseline + 100
    gradient = torch.autograd.grad(loss, decoded["atom37_coords"])[0]
    assert torch.isfinite(gradient).all()
    assert abs(float(gradient[0, 1, 0, 2])) > 1


def test_local_geometry_is_rigid_invariant_and_penalizes_opposite_chirality():
    spec, decoded = _fixture()
    # Put the backbone in a single plane so CB reflection preserves all
    # pair distances but changes handedness at the one actually observed CB.
    decoded["atom37_coords"][..., 2] = 0
    decoded["atom37_coords"][0, 1, 3, 2] = -1.5
    normal = local_geometry(decoded, spec, spec.master_atoms(decoded))
    inverted = copy.deepcopy(decoded)
    inverted["atom37_coords"][0, 1, 3, 2] = 1.5
    wrong = local_geometry(inverted, spec, spec.master_atoms(inverted))
    assert float(wrong - normal) > 0.5
    rotated = copy.deepcopy(decoded)
    rotation = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    rotated["atom37_coords"] = decoded["atom37_coords"] @ rotation.T + torch.tensor([10.0, -3.0, 2.0])
    value = local_geometry(rotated, spec, spec.master_atoms(rotated))
    torch.testing.assert_close(value, normal, atol=1e-11, rtol=0)


def test_outer_cpu_autocast_does_not_round_geometry_or_change_loss_gradients():
    spec, decoded = _fixture()
    decoded["atom37_coords"] = decoded["atom37_coords"].float().requires_grad_(True)
    objective = CrystalObjective(spec)
    reference, expected_info = objective(None, decoded)
    reference_grad = torch.autograd.grad(reference, decoded["atom37_coords"])[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual, actual_info = objective(None, decoded)
        assert torch.is_autocast_enabled("cpu")
    # The controller also disables AMP during backward. A function's forward
    # context cannot change the caller's later autograd.grad execution context.
    actual_grad = torch.autograd.grad(actual, decoded["atom37_coords"])[0]
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    torch.testing.assert_close(actual_grad, reference_grad, atol=0, rtol=0)
    assert actual_info == expected_info


@pytest.mark.parametrize("weights", [{"unknown": 1}, {"density": -1}, {"repulsion": np.inf}, {"contact": np.nan}])
def test_invalid_objective_weights_fail_explicitly(weights):
    spec, _ = _fixture()
    with pytest.raises(ValueError):
        CrystalObjective(spec, weights=weights)
