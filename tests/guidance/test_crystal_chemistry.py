"""Independent small-peptide checks for optimization geometry (not scientific QC)."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import Tensor

from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
from rfproteina.guidance.crystal.chemistry import (
    GeometryMeasurements,
    compare_geometry,
    interval_violation,
    measure_master_geometry,
)


def peptide_fixture(*, dtype: torch.dtype = torch.float64, context: bool = True) -> dict[str, Tensor]:
    """An analytic, nondegenerate L-chiral planar dipeptide plus optional context.

    Angles and lengths are assigned independently in the xy plane. CB points
    toward -z, giving a positive (N-CA) cross (C-CA) dot (CB-CA). It is a numerical
    fixture, not a claim of an experimentally observed peptide or a QC-positive protein.
    """
    xyz = torch.zeros((1, 4 if context else 2, 37, 3), dtype=dtype)

    def polar(length: float, degrees: float) -> Tensor:
        radians = math.radians(degrees)
        return xyz.new_tensor([length * math.cos(radians), length * math.sin(radians), 0.0])

    xyz[0, 0, 0] = polar(1.46, 111)
    xyz[0, 0, 2] = polar(1.53, 0)
    xyz[0, 0, 4] = xyz[0, 0, 2] + polar(1.24, 60)
    xyz[0, 1, 0] = xyz[0, 0, 2] + polar(1.33, -64)
    xyz[0, 1, 1] = xyz[0, 1, 0] + polar(1.46, -6)
    xyz[0, 1, 2] = xyz[0, 1, 1] + polar(1.53, 63)
    xyz[0, 1, 4] = xyz[0, 1, 2] + polar(1.24, 3)
    xyz[0, :2, 3] = xyz[0, :2, 1] + xyz.new_tensor([0, 0, -1.5])
    if context:
        xyz[0, 2:] = xyz[0, :2] + xyz.new_tensor([11, -17, 5])
    mask = torch.zeros(xyz.shape[:-1], dtype=torch.bool)
    mask[..., [0, 1, 2, 3, 4]] = True
    return {
        "atom37_coords": xyz,
        "atom_mask": mask,
        "residue_type": torch.full(xyz.shape[:2], int(UNIFIED_ATOM37_ENCODING.token_to_idx["ALA"])),
        "padding_mask": torch.ones(xyz.shape[:2], dtype=torch.bool),
    }


def _measure(decoded: dict[str, Tensor]) -> GeometryMeasurements:
    return measure_master_geometry(decoded, chain_length=2)


def _loss(decoded: dict[str, Tensor]) -> Tensor:
    return sum(series.penalty.sum() for series in _measure(decoded).families.values())


def _stretch(decoded: dict[str, Tensor], residue: int, atom: int, center: int, length: float) -> None:
    p = decoded["atom37_coords"]
    direction = p[0, residue, atom] - p[0, residue, center]
    p[0, residue, atom] = p[0, residue, center] + length * direction / torch.linalg.vector_norm(direction)


def test_independently_constructed_peptide_values_and_stable_item_ids() -> None:
    measured = _measure(peptide_fixture())
    assert measured.all_nondegenerate
    expected = {
        "N-CA": [1.46, 1.46],
        "CA-C": [1.53, 1.53],
        "C-O": [1.24, 1.24],
        "C-N": [1.33],
        "N-CA-C": [111, 111],
        "CA-C-O": [120, 120],
        "CA-C-N": [116],
        "C-N-CA": [122],
        "O-C-N": [124],
        "carbonyl_plane": [0],
        "omega_plane": [0],
        "chirality": [math.sin(math.radians(111))] * 2,
    }
    assert measured.families.keys() == expected.keys()
    for name, values in expected.items():
        family = measured.families[name]
        torch.testing.assert_close(family.values, family.values.new_tensor(values), atol=1e-12, rtol=0)
        assert family.residue_index.tolist() == list(range(len(values)))
        assert family.next_residue_involved == (len(values) == 1)
        assert not bool(family.violation.any())
        assert not bool(family.degeneracy_penalty.any())
        expected_scale = {"bond": 0.08, "angle": 20, "plane": math.sin(math.radians(20)), "chirality": 0.05}
        assert family.scale == expected_scale[family.group]
    assert compare_geometry(measured, measured).passed


def test_ocn_detects_in_plane_carbonyl_rotation_without_bond_changes() -> None:
    decoded = peptide_fixture()
    before = _measure(decoded)
    p = decoded["atom37_coords"]
    direction = p[0, 1, 0] - p[0, 0, 2]
    p[0, 0, 4] = p[0, 0, 2] + 1.24 * direction / torch.linalg.vector_norm(direction)
    after = _measure(decoded)
    assert after.families["O-C-N"].values.item() == pytest.approx(0, abs=1e-12)
    assert after.families["O-C-N"].violation.item() > 100
    assert after.families["carbonyl_plane"].values.item() == 0
    for key in ("N-CA", "CA-C", "C-O", "C-N"):
        torch.testing.assert_close(before.families[key].values, after.families[key].values)
    assert not compare_geometry(before, after).passed


def test_carbonyl_plane_detects_oxygen_rotation_while_caco_and_omega_are_unchanged() -> None:
    decoded = peptide_fixture()
    before = _measure(decoded)
    p = decoded["atom37_coords"]
    offset = p[0, 0, 4] - p[0, 0, 2]
    phi = math.radians(60)
    p[0, 0, 4] = p[0, 0, 2] + p.new_tensor([offset[0], offset[1] * math.cos(phi), offset[1] * math.sin(phi)])
    after = _measure(decoded)
    assert abs(after.families["carbonyl_plane"].values.item()) == pytest.approx(0.75)
    assert after.families["carbonyl_plane"].violation.item() > 0
    for key in ("C-O", "CA-C-O", "omega_plane"):
        torch.testing.assert_close(before.families[key].values, after.families[key].values)


def test_omega_accepts_both_planar_signs_and_rejects_twist() -> None:
    decoded = peptide_fixture()
    p = decoded["atom37_coords"]
    c0, n1, ca1 = (p[0, residue, slot].clone() for residue, slot in ((0, 2), (1, 0), (1, 1)))
    axis = (n1 - c0) / torch.linalg.vector_norm(n1 - c0)
    offset = ca1 - n1
    parallel = (offset * axis).sum() * axis
    perpendicular = offset - parallel
    p[0, 1, 1] = n1 + parallel - perpendicular
    assert _measure(decoded).families["omega_plane"].values.item() == pytest.approx(0, abs=1e-12)
    p[0, 1, 1] = n1 + parallel + torch.linalg.cross(axis, perpendicular)
    omega = _measure(decoded).families["omega_plane"]
    assert omega.values.item() == pytest.approx(1)
    assert omega.violation.item() > 0
    assert not bool(omega.degenerate.any())


def test_chirality_wrong_side_and_gly_actual_cb_scope() -> None:
    decoded = peptide_fixture()
    decoded["atom37_coords"][0, 0, 3, 2] *= -1
    measured = _measure(decoded)
    assert measured.families["chirality"].values[0] < 0
    assert measured.families["chirality"].violation[0] > 0.9
    decoded["residue_type"][0, 0] = int(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"])
    decoded["atom37_coords"][0, 0, 3] = math.nan
    measured = _measure(decoded)
    assert measured.families["chirality"].residue_index.tolist() == [1]
    assert measured.families["chirality"].violation.tolist() == [0]


def test_all_gly_empty_chirality_is_valid() -> None:
    decoded = peptide_fixture(context=False)
    decoded["residue_type"][:] = int(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"])
    decoded["atom_mask"][..., 3] = False
    decoded["atom37_coords"][..., 3, :] = math.nan
    measured = _measure(decoded)
    assert measured.families["chirality"].values.numel() == 0
    assert measured.all_nondegenerate and compare_geometry(measured, measured).passed


def test_context_non_scope_atoms_and_terminal_boundary_are_ignored() -> None:
    decoded = peptide_fixture()
    before = _measure(decoded)
    decoded["atom37_coords"][0, 2:] = math.nan
    decoded["atom37_coords"][0, :2, 5:] = math.nan
    decoded["atom_mask"][0, 2:] = False
    decoded["residue_type"][0, 2:] = -1
    decoded["padding_mask"][0, 2:] = False
    after = _measure(decoded)
    for name, family in before.families.items():
        torch.testing.assert_close(family.values, after.families[name].values, atol=0, rtol=0)
    assert after.families["C-N"].values.numel() == 1
    # Atoms of residue 2 are not interpreted as the next residue after the master.
    assert after.families["O-C-N"].residue_index.tolist() == [0]
    decoded["atom37_coords"].requires_grad_(True)
    _loss(decoded).backward()
    gradient = decoded["atom37_coords"].grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert not bool(gradient[0, 2:].any()) and not bool(gradient[0, :2, 5:].any())


def test_rigid_invariance_and_covariant_gradient_against_independent_rotation() -> None:
    decoded = peptide_fixture()
    _stretch(decoded, 0, 0, 1, 1.1)
    decoded["atom37_coords"][0, 0, 4, 2] = 1.1
    original = decoded["atom37_coords"].clone().requires_grad_(True)
    # Rodrigues formula, independently constructed in NumPy, proper arbitrary rotation.
    axis = np.array([2.0, -1.0, 3.0])
    axis /= np.linalg.norm(axis)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = torch.tensor(np.eye(3) + math.sin(0.7) * skew + (1 - math.cos(0.7)) * skew @ skew)
    transformed = (original.detach() @ rotation.T + original.new_tensor([4.1, -2.7, 0.3])).requires_grad_(True)
    left = {**decoded, "atom37_coords": original}
    right = {**decoded, "atom37_coords": transformed}
    for name, series in _measure(left).families.items():
        other = _measure(right).families[name]
        torch.testing.assert_close(series.values, other.values, atol=1e-11, rtol=1e-11)
        assert torch.equal(series.degenerate, other.degenerate)
    gl = torch.autograd.grad(_loss(left), original)[0]
    gr = torch.autograd.grad(_loss(right), transformed)[0]
    assert gl.norm() > 1
    torch.testing.assert_close(gr, gl @ rotation.T, atol=1e-9, rtol=1e-10)
    torch.testing.assert_close(gl.sum((0, 1, 2)), gl.new_zeros(3), atol=1e-10, rtol=0)


def test_gradient_matches_coordinate_finite_differences() -> None:
    decoded = peptide_fixture()
    _stretch(decoded, 0, 0, 1, 1.1)
    decoded["atom37_coords"][0, 0, 4, 2] = 1.1
    xyz = decoded["atom37_coords"].requires_grad_(True)
    gradient = torch.autograd.grad(_loss(decoded), xyz)[0]
    for atom, dimension in ((0, 0), (0, 1), (1, 2), (2, 0), (4, 2), (3, 2)):
        plus, minus = xyz.detach().clone(), xyz.detach().clone()
        plus[0, 0, atom, dimension] += 1e-6
        minus[0, 0, atom, dimension] -= 1e-6
        difference = (_loss({**decoded, "atom37_coords": plus}) - _loss({**decoded, "atom37_coords": minus})) / 2e-6
        assert gradient[0, 0, atom, dimension].item() == pytest.approx(difference.item(), rel=1e-6, abs=1e-7)


def test_per_item_guard_allows_bad_bond_repair_but_rejects_new_or_worsening_errors() -> None:
    normal = peptide_fixture()
    bad = peptide_fixture()
    _stretch(bad, 0, 0, 1, 0.8)
    repaired = peptide_fixture()
    _stretch(repaired, 0, 0, 1, 1.0)
    worse = peptide_fixture()
    _stretch(worse, 0, 0, 1, 0.7)
    assert compare_geometry(_measure(bad), _measure(repaired), normalized_tolerance=0).passed
    assert not compare_geometry(_measure(normal), _measure(bad)).passed
    assert not compare_geometry(_measure(bad), _measure(worse)).passed
    # A real 0.2 A repair can pass even though the old absolute-motion guard would reject it.
    assert (_measure(repaired).families["N-CA"].values - _measure(bad).families["N-CA"].values)[0] > 0.19


def test_improvement_cannot_compensate_worsening_of_another_bond() -> None:
    before, after = peptide_fixture(), peptide_fixture()
    _stretch(before, 0, 0, 1, 0.8)
    _stretch(after, 0, 0, 1, 1.4)
    _stretch(after, 1, 4, 2, 1.5)
    bm, am = _measure(before), _measure(after)
    assert _loss(after) < _loss(before)
    comparison = compare_geometry(bm, am)
    assert bool(comparison.nonworsening["N-CA"].all())
    assert not bool(comparison.nonworsening["C-O"].all())
    assert not comparison.passed


def test_normalized_tolerance_is_numeric_allowance_and_can_be_zero() -> None:
    before = peptide_fixture()
    _stretch(before, 0, 0, 1, 1.7)
    baseline = _measure(before)
    for multiplier, expected in ((0.5, True), (2, False)):
        after = peptide_fixture()
        _stretch(after, 0, 0, 1, 1.7 + 0.08 * 1e-5 * multiplier)
        assert compare_geometry(baseline, _measure(after)).passed is expected
        assert not compare_geometry(baseline, _measure(after), normalized_tolerance=0).passed


@pytest.mark.parametrize("kind", ["zero_bond", "zero_oxygen", "collinear_plane", "zero_ca"])
def test_degenerate_vectors_or_planes_are_finite_flagged_and_never_pass(kind: str) -> None:
    decoded = peptide_fixture()
    p = decoded["atom37_coords"]
    if kind == "zero_bond":
        p[0, 0, 0] = p[0, 0, 1]
    elif kind == "zero_oxygen":
        p[0, 0, 4] = p[0, 0, 2]
    elif kind == "collinear_plane":
        p[0, 1, 0] = p[0, 0, 2] + p.new_tensor([1.33, 0, 0])
    else:
        p[0, 0, 1] = p[0, 0, 2]
    p.requires_grad_(True)
    measured = _measure(decoded)
    assert not measured.all_nondegenerate
    assert not compare_geometry(measured, measured).passed
    assert sum(series.degeneracy_penalty.sum() for series in measured.families.values()) > 0
    for series in measured.families.values():
        assert torch.isfinite(series.values).all() and torch.isfinite(series.penalty).all()
    _loss(decoded).backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()


def test_cpu_autocast_and_input_preservation() -> None:
    decoded = peptide_fixture(dtype=torch.float32)
    _stretch(decoded, 0, 0, 1, 1.1)
    decoded["atom37_coords"][0, 0, 4, 2] = 1.1
    snapshots = {key: value.clone() for key, value in decoded.items()}
    xyz = decoded["atom37_coords"].requires_grad_(True)
    baseline = _loss(decoded)
    gradient = torch.autograd.grad(baseline, xyz)[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = _loss(decoded)
        actual_gradient = torch.autograd.grad(actual, xyz)[0]
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    torch.testing.assert_close(actual_gradient, gradient, atol=0, rtol=0)
    for key, value in decoded.items():
        torch.testing.assert_close(value, snapshots[key], atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_coordinates_promoted_without_detaching(dtype: torch.dtype) -> None:
    decoded = peptide_fixture(dtype=dtype)
    _stretch(decoded, 0, 0, 1, 1.1)
    decoded["atom37_coords"].requires_grad_(True)
    measured = _measure(decoded)
    assert all(series.values.dtype == torch.float32 for series in measured.families.values())
    _loss(decoded).backward()
    assert decoded["atom37_coords"].grad is not None
    assert torch.isfinite(decoded["atom37_coords"].grad).all()


@pytest.mark.parametrize("bad", ["N", "CB", "mask_dtype", "padding", "UNK", "sequence_dtype", "shape", "nan"])
def test_invalid_actual_atom_contract_is_rejected(bad: str) -> None:
    decoded = peptide_fixture()
    if bad in ("N", "CB"):
        decoded["atom_mask"][0, 0, 0 if bad == "N" else 3] = False
    elif bad == "mask_dtype":
        decoded["atom_mask"] = decoded["atom_mask"].float()
    elif bad == "padding":
        decoded["padding_mask"][0, 0] = False
    elif bad == "UNK":
        decoded["residue_type"][0, 0] = int(UNIFIED_ATOM37_ENCODING.token_to_idx["UNK"])
    elif bad == "sequence_dtype":
        decoded["residue_type"] = decoded["residue_type"].float()
    elif bad == "shape":
        decoded["atom37_coords"] = decoded["atom37_coords"].squeeze(0)
    else:
        decoded["atom37_coords"][0, 0, 4, 0] = math.nan
    with pytest.raises((ValueError, FloatingPointError)):
        _measure(decoded)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chain_length": 1},
        {"chain_length": True},
        {"chain_length": 20},
        {"chain_length": 2, "gly_index": -1},
        {"chain_length": 2, "length_epsilon": 0},
        {"chain_length": 2, "plane_epsilon": math.nan},
    ],
)
def test_measurement_parameter_validation(kwargs: dict[str, int | float]) -> None:
    with pytest.raises(ValueError):
        measure_master_geometry(peptide_fixture(), **kwargs)


@pytest.mark.parametrize("tolerance", [-1.0, math.nan, math.inf, True])
def test_comparison_tolerance_validation(tolerance: float) -> None:
    measured = _measure(peptide_fixture())
    with pytest.raises(ValueError):
        compare_geometry(measured, measured, normalized_tolerance=tolerance)


def test_comparison_rejects_incompatible_definitions_and_residue_ids() -> None:
    measured = _measure(peptide_fixture())
    series = measured.families["C-O"]
    for changed in (replace(series, scale=0.1), replace(series, residue_index=series.residue_index.flip(0))):
        with pytest.raises(ValueError):
            compare_geometry(measured, GeometryMeasurements({**measured.families, "C-O": changed}))
    with pytest.raises(ValueError):
        compare_geometry(measured, GeometryMeasurements({}))


def test_interval_violation_exact_unsigned_distance_and_derivative() -> None:
    values = torch.tensor([-2.0, 0.5, 3.0], dtype=torch.float64, requires_grad=True)
    errors = interval_violation(values, 0, 1)
    torch.testing.assert_close(errors, values.new_tensor([2, 0, 2]))
    torch.testing.assert_close(torch.autograd.grad(errors.sum(), values)[0], values.new_tensor([-1, 0, 1]))
    for lower, upper in ((1, 0), (0, math.inf)):
        with pytest.raises(ValueError):
            interval_violation(values, lower, upper)
