"""Synthetic crystal geometry checks: no checkpoints, files, or protein data."""

import copy
import itertools

import numpy as np
import pytest
import torch

from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
from rfproteina.guidance.crystal.geometry import CrystalSpec


def _homogeneous(rotation=None, translation=None):
    value = np.eye(4)
    if rotation is not None:
        value[:3, :3] = rotation
    if translation is not None:
        value[:3, 3] = translation
    return value


def _spec_data(length=3):
    """A general-position C4 orbit plus two translated conditioning frames."""
    cell = np.diag([30.0, 30.0, 40.0])
    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotations = [np.linalg.matrix_power(quarter_turn, power) for power in range(4)]
    operators = [_homogeneous(rotation) for rotation in rotations]
    frames = [operator.copy() for operator in operators]
    frames += [_homogeneous(translation=cell[:, 2]), _homogeneous(rotations[2], -cell[:, 2])]
    return {
        "chain_length": length,
        "cell_A": cell.tolist(),
        "operators_fractional": [operator.tolist() for operator in operators],
        "frames_A": [frame.tolist() for frame in frames],
        "anchor_A": [4.0, -3.0, 2.0],
        "gly_index": int(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"]),
    }


def _numpy_tied(master_nm, data):
    master_world_nm = master_nm - master_nm.mean(axis=0) + np.asarray(data["anchor_A"]) / 10
    copies = [
        master_world_nm @ np.asarray(frame)[:3, :3].T + np.asarray(frame)[:3, 3] / 10 for frame in data["frames_A"]
    ]
    shell = np.concatenate(copies)
    return (shell - shell.mean(axis=0))[None]


def test_tie_ca_matches_independent_world_construction_and_nm_units():
    data = _spec_data()
    spec = CrystalSpec.from_dict(data)
    master = torch.tensor([[0.1, 0.2, -0.3], [0.4, -0.2, 0.7], [-0.4, 0.9, 0.2]], dtype=torch.float64)
    tied = spec.tie_ca(master)
    assert spec.frame_count == 6
    assert spec.token_count == 18
    assert tied.shape == (1, 18, 3)
    np.testing.assert_allclose(tied.detach().numpy(), _numpy_tied(master.numpy(), data), atol=1e-12, rtol=0)
    torch.testing.assert_close(tied.mean(dim=1), torch.zeros((1, 3), dtype=master.dtype), atol=1e-12, rtol=0)
    # A 40-Angstrom lattice translation is 4 nm, never 40 nm or 0.4 nm.
    torch.testing.assert_close(tied[0, 12:15] - tied[0, :3], master.new_tensor([0, 0, 4]).expand(3, -1))


def test_tie_ca_is_invariant_to_master_translation():
    spec = CrystalSpec.from_dict(_spec_data())
    master = torch.tensor([[0.0, 0.1, 0.2], [0.3, 0.5, 0.7], [-0.4, 0.2, -0.1]], dtype=torch.float64)
    torch.testing.assert_close(spec.tie_ca(master), spec.tie_ca(master + master.new_tensor([2.0, -3.0, 0.8])))


def test_tie_ca_gradient_includes_rotations_and_center_gauge():
    data = _spec_data()
    spec = CrystalSpec.from_dict(data)
    rng = np.random.default_rng(20261128)
    values = rng.normal(size=(3, 3))
    target = rng.normal(size=(1, 18, 3))
    master = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    energy = 0.5 * (spec.tie_ca(master) - torch.tensor(target)).square().sum()
    (actual,) = torch.autograd.grad(energy, master)
    expected = np.zeros_like(values)
    epsilon = 1e-6
    for index in np.ndindex(values.shape):
        plus = values.copy()
        minus = values.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        e_plus = 0.5 * np.square(_numpy_tied(plus, data) - target).sum()
        e_minus = 0.5 * np.square(_numpy_tied(minus, data) - target).sum()
        expected[index] = (e_plus - e_minus) / (2 * epsilon)
    np.testing.assert_allclose(actual.numpy(), expected, atol=2e-7, rtol=1e-6)
    torch.testing.assert_close(actual.sum(dim=0), master.new_zeros(3), atol=1e-11, rtol=0)


def test_expand_atoms_is_exact_cartesian_copy_without_recentring():
    data = _spec_data()
    spec = CrystalSpec.from_dict(data)
    master = torch.tensor([[1.2, 2.3, 3.4], [-2.0, 0.0, 5.0]], dtype=torch.float64, requires_grad=True)
    expanded = spec.expand_atoms(master).reshape(spec.frame_count, len(master), 3)
    expected = np.asarray(
        [master.detach().numpy() @ np.asarray(frame)[:3, :3].T + np.asarray(frame)[:3, 3] for frame in data["frames_A"]]
    )
    np.testing.assert_allclose(expanded.detach().numpy(), expected, atol=1e-12, rtol=0)
    expanded.square().sum().backward()
    assert master.grad is not None and torch.isfinite(master.grad).all()


def test_c2_pair_backpropagates_both_endpoints_to_same_master():
    data = _spec_data(length=3)
    c2 = _homogeneous(np.diag([-1.0, -1.0, 1.0]))
    data["operators_fractional"] = [np.eye(4).tolist(), c2.tolist()]
    data["frames_A"] = [np.eye(4).tolist(), c2.tolist()]
    spec = CrystalSpec.from_dict(data)
    master = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    copies = spec.expand_atoms(master).reshape(2, 1, 3)
    distance = torch.linalg.vector_norm(copies[0, 0] - copies[1, 0])
    energy = 0.5 * torch.relu(3.0 - distance).square()
    (gradient,) = torch.autograd.grad(energy, master)
    # World-coordinate endpoint gradients cancel, but the master derivative does not.
    torch.testing.assert_close(gradient, master.new_tensor([[-2.0, 0.0, 0.0]]), atol=1e-12, rtol=0)


def test_actual_200_by_six_contract_without_loading_a_model():
    spec = CrystalSpec.from_dict(_spec_data(length=200))
    master = torch.linspace(-1, 1, 600, dtype=torch.float64).reshape(200, 3)
    assert spec.token_count == 1200
    assert spec.tie_ca(master).shape == (1, 1200, 3)


@pytest.mark.parametrize("field", ["cell_A", "operators_fractional", "frames_A", "anchor_A"])
def test_nonfinite_crystal_metadata_is_rejected(field):
    data = copy.deepcopy(_spec_data())
    value = np.asarray(data[field], dtype=float)
    value.flat[0] = np.nan
    data[field] = value.tolist()
    with pytest.raises(ValueError):
        CrystalSpec.from_dict(data)


def test_improper_frame_rotation_is_rejected():
    data = _spec_data()
    data["frames_A"][1][0][0] = -1.0
    data["frames_A"][1][0][1] = 0.0
    data["frames_A"][1][1][0] = 0.0
    data["frames_A"][1][1][1] = 1.0
    with pytest.raises(ValueError):
        CrystalSpec.from_dict(data)


def test_singular_cell_is_rejected():
    data = _spec_data()
    data["cell_A"][2][2] = 0.0
    with pytest.raises(ValueError):
        CrystalSpec.from_dict(data)


def test_periodic_pairs_match_brute_force_in_a_skew_cell():
    data = _spec_data()
    cell = np.array([[12.0, 4.0, 0.0], [0.0, 10.0, 2.0], [0.0, 0.0, 9.0]])
    data["cell_A"] = cell.tolist()
    data["operators_fractional"] = [np.eye(4).tolist()]
    data["frames_A"] = [np.eye(4).tolist(), _homogeneous(translation=cell[:, 2]).tolist()]
    spec = CrystalSpec.from_dict(data)
    # The third atom lies outside the first cell: a fixed +/- one-cell box is insufficient.
    points = np.array([[0.2, 0.1, 0.3], [11.4, -0.1, 0.3], [28.4, 12.0, 9.4]])
    cutoff = 1.6
    observed = {
        (pair.op_index, tuple(pair.shift), int(i), int(j))
        for pair in spec.periodic_pairs(points, cutoff)
        for i, j in zip(pair.i, pair.j, strict=True)
    }
    expected = set()
    for shift in itertools.product(range(-4, 5), repeat=3):
        if shift == (0, 0, 0):
            continue
        mate = points + cell @ np.asarray(shift)
        distances = np.linalg.norm(points[:, None] - mate[None], axis=-1)
        expected.update((0, shift, int(i), int(j)) for i, j in np.argwhere(distances < cutoff))
    assert expected
    assert observed == expected
    assert any(max(abs(s) for s in key[1]) > 1 for key in observed)
    # Every directed relation has its inverse, with source/target indices swapped.
    for op_index, shift, i, j in observed:
        assert (op_index, tuple(-s for s in shift), j, i) in observed


def test_full_periodic_neighbors_are_not_limited_to_conditioning_frames():
    data = _spec_data()
    data["frames_A"] = [data["frames_A"][0], data["frames_A"][4]]
    spec = CrystalSpec.from_dict(data)
    pairs = spec.periodic_pairs(np.array([[0.3, 0.0, 0.0]]), 0.7)
    assert {pair.op_index for pair in pairs if len(pair.i)} == {1, 2, 3}
    assert all(tuple(pair.shift) == (0, 0, 0) for pair in pairs if len(pair.i))


def test_periodic_image_limit_fails_instead_of_truncating():
    spec = CrystalSpec.from_dict(_spec_data())
    with pytest.raises((ValueError, RuntimeError), match="(?i)(image|limit|exceed)"):
        spec.periodic_pairs(np.array([[0.3, 0.0, 0.0]]), 40.0, max_images=1)


def _decoded_fixture(data):
    length = data["chain_length"]
    count = length * len(data["frames_A"])
    coordinates = torch.zeros((1, count, 37, 3), dtype=torch.float64)
    mask = torch.zeros((1, count, 37), dtype=torch.bool)
    sequence = torch.full((1, count), int(UNIFIED_ATOM37_ENCODING.token_to_idx["ALA"]), dtype=torch.long)
    for index in range(count):
        for atom, offset in [
            (0, [-1.1, 0.2, 0.0]),
            (1, [0.0, 0.0, 0.0]),
            (2, [1.3, 0.0, 0.0]),
            (4, [1.7, 1.0, 0.0]),
            (3, [0.0, 1.4, 0.0]),
        ]:
            coordinates[0, index, atom] = torch.tensor(offset) + torch.tensor([3.7 * index, 0.2 * index, -0.1 * index])
            mask[0, index, atom] = True
    sequence[0, 0] = data["gly_index"]
    # A bogus observed GLY CB and an arbitrary other sidechain must both be excluded.
    mask[0, 0, 3] = True
    mask[0, 2, 3] = False
    mask[:, :, 5] = True
    return {
        "atom37_coords": coordinates,
        "atom_mask": mask,
        "residue_type": sequence,
        "padding_mask": torch.ones((1, count), dtype=torch.bool),
    }


def test_master_atoms_use_actual_non_gly_cb_and_ignore_other_sidechains():
    data = _spec_data()
    spec = CrystalSpec.from_dict(data)
    decoded = _decoded_fixture(data)
    atoms = spec.master_atoms(decoded)
    assert atoms.mask.shape == (3, 5)
    assert atoms.xyz.shape == (13, 3)
    assert int((atoms.kind == 4).sum()) == 1
    assert not atoms.mask[0, 4] and not atoms.mask[2, 4]
    assert int(atoms.residue[atoms.kind == 4][0]) == 1
    ca = atoms.xyz[atoms.kind == 1]
    torch.testing.assert_close(ca.mean(0), ca.new_tensor(data["anchor_A"]), atol=1e-12, rtol=0)
    changed = {key: value.clone() for key, value in decoded.items()}
    changed["atom37_coords"][:, :, 5] = 1e6
    changed["atom37_coords"][0, 0, 3] = -1e6
    changed["atom37_coords"][0, 2, 3] = -1e6
    torch.testing.assert_close(atoms.xyz, spec.master_atoms(changed).xyz)


def test_master_atoms_full_atom_gradient_has_ca_only_center_gauge():
    data = _spec_data()
    spec = CrystalSpec.from_dict(data)
    decoded = _decoded_fixture(data)
    decoded["atom37_coords"].requires_grad_(True)
    atoms = spec.master_atoms(decoded)
    energy = 0.5 * atoms.xyz.square().sum()
    (gradient,) = torch.autograd.grad(energy, decoded["atom37_coords"])
    expected = torch.zeros_like(gradient)
    slots = [0, 1, 2, 4, 3]
    for row, residue, kind in zip(atoms.xyz.detach(), atoms.residue, atoms.kind, strict=True):
        expected[0, int(residue), slots[int(kind)]] += row
    expected[0, :3, 1] -= atoms.xyz.detach().sum(0) / 3
    torch.testing.assert_close(gradient, expected, atol=1e-11, rtol=0)
    torch.testing.assert_close(gradient.sum(dim=(0, 1, 2)), gradient.new_zeros(3), atol=1e-11, rtol=0)
    assert not gradient[0, 0, 3].any()
    assert not gradient[:, :, 5].any()


def test_periodic_distance_gradient_uses_both_same_master_endpoints():
    from rfproteina.guidance.crystal.geometry import pair_distances

    data = _spec_data()
    c2 = _homogeneous(np.diag([-1.0, -1.0, 1.0]))
    data["operators_fractional"] = [np.eye(4).tolist(), c2.tolist()]
    data["frames_A"] = [np.eye(4).tolist(), c2.tolist()]
    spec = CrystalSpec.from_dict(data)
    point = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    pairs = spec.periodic_pairs(point, 3.0)
    assert len(pairs) == 1 and pairs[0].op_index == 1
    distance = pair_distances(point, pairs[0])
    energy = 0.5 * torch.relu(3.0 - distance).square().sum()
    (gradient,) = torch.autograd.grad(energy, point)
    torch.testing.assert_close(gradient, point.new_tensor([[-2.0, 0.0, 0.0]]), atol=1e-12, rtol=0)


def test_incomplete_operator_group_is_rejected():
    data = _spec_data()
    data["operators_fractional"] = data["operators_fractional"][:2]
    with pytest.raises(ValueError, match="(?i)closed"):
        CrystalSpec.from_dict(data)


def test_contact_must_resolve_to_an_actual_lattice_operation():
    data = _spec_data()
    data["contacts_A"] = [_homogeneous(translation=[0.25, 0.0, 0.0]).tolist()]
    with pytest.raises(ValueError, match="(?i)(group|lattice)"):
        CrystalSpec.from_dict(data)


def test_body_centered_sixteen_operator_group_is_separate_from_six_frames():
    data = _spec_data()
    rz = np.asarray(data["operators_fractional"])[1, :3, :3]
    rx = np.diag([1.0, -1.0, -1.0])
    rotations = [np.linalg.matrix_power(rz, k) @ turn for turn in [np.eye(3), rx] for k in range(4)]
    data["operators_fractional"] = [
        _homogeneous(rotation, centering).tolist()
        for centering in [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
        for rotation in rotations
    ]
    spec = CrystalSpec.from_dict(data)
    assert len(spec.operators) == 16
    assert spec.frame_count == 6
    assert spec.token_count == 18
    observed = spec.periodic_pairs(np.array([[0.2, 0.1, 0.3]]), 1.0)
    assert {pair.op_index for pair in observed} == set(range(1, 8))


@pytest.mark.parametrize("failure", ["missing_N", "padding", "nan_present"])
def test_incomplete_or_nonfinite_master_is_not_silently_scored(failure):
    data = _spec_data()
    decoded = _decoded_fixture(data)
    if failure == "missing_N":
        decoded["atom_mask"][0, 1, 0] = False
    elif failure == "padding":
        decoded["padding_mask"][0, 1] = False
    else:
        decoded["atom37_coords"][0, 1, 0, 0] = torch.nan
    with pytest.raises(ValueError):
        CrystalSpec.from_dict(data).master_atoms(decoded)


def test_public_vocabulary_val_is_valid_and_mask_token_is_not_a_protein_residue():
    data = _spec_data()
    decoded = _decoded_fixture(data)
    decoded["residue_type"][0, 1] = int(UNIFIED_ATOM37_ENCODING.token_to_idx["VAL"])
    atoms = CrystalSpec.from_dict(data).master_atoms(decoded)
    assert atoms.mask[1, 4]
    decoded["residue_type"][0, 1] = int(UNIFIED_ATOM37_ENCODING.token_to_idx["<M>"])
    with pytest.raises(ValueError, match="(?i)(canonical|protein|residue)"):
        CrystalSpec.from_dict(data).master_atoms(decoded)


def test_geometry_and_pair_distance_helpers_preserve_fp32_under_outer_autocast():
    from rfproteina.guidance.crystal.geometry import pair_distances

    spec = CrystalSpec.from_dict(_spec_data())
    points = torch.tensor(
        [[0.31234, 0.12435, 0.21234], [0.11287, 0.45321, -0.15234], [-0.33456, 0.12754, 0.21543]], dtype=torch.float32
    )
    reference_expanded, reference_tied = spec.expand_atoms(points), spec.tie_ca(points)
    relation = spec.periodic_pairs(points, 1.0)[0]
    reference_distance = pair_distances(points, relation)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expanded, tied = spec.expand_atoms(points), spec.tie_ca(points)
        distances = pair_distances(points, relation)
        assert torch.is_autocast_enabled("cpu")
    torch.testing.assert_close(expanded, reference_expanded, atol=0, rtol=0)
    torch.testing.assert_close(tied, reference_tied, atol=0, rtol=0)
    torch.testing.assert_close(distances, reference_distance, atol=0, rtol=0)


def test_full_atom_export_uses_the_same_world_anchor_and_ca_gauge_as_conditioning():
    data = _spec_data()
    spec, decoded = CrystalSpec.from_dict(data), _decoded_fixture(data)
    master = decoded["atom37_coords"][0, : spec.chain_length]
    world = master - master[:, 1].mean(0) + master.new_tensor(data["anchor_A"])
    exact = spec.expand_atoms(world)
    expected_centers = torch.stack(
        [
            master.new_tensor(operation[:3, :3]) @ master.new_tensor(data["anchor_A"])
            + master.new_tensor(operation[:3, 3])
            for operation in np.asarray(data["frames_A"])
        ]
    )
    torch.testing.assert_close(exact[:, :, 1].mean(1), expected_centers, atol=1e-12, rtol=0)
    conditioning_ca = exact[:, :, 1].reshape(1, spec.token_count, 3)
    conditioning_ca = (conditioning_ca - conditioning_ca.mean(1, keepdim=True)) / 10
    torch.testing.assert_close(conditioning_ca, spec.tie_ca(master[:, 1] / 10), atol=1e-12, rtol=0)
