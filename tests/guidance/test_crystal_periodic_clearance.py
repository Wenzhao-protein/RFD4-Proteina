"""Independent lattice oracle and phase-isolation checks for repulsion buffers."""

from copy import deepcopy
from itertools import product

import numpy as np
import pytest
import torch
from test_crystal_objective import _fixture
from test_crystal_terminal_weights import factory_config

from rfproteina.guidance.crystal.controller import build_controller
from rfproteina.guidance.crystal.objective import CrystalObjective


def oracle(spec, decoded, margin, topk=16):
    atoms = spec.master_atoms(decoded)
    x = atoms.xyz.detach().numpy()
    kinds = atoms.kind
    radii = [1.265, 1.575, 1.615, 0.945]
    penalties, physical, buffered = [], [], []
    # Complete 3x3x3 lattice suffices for this synthetic 30x30x40 A cell.
    for shift in product([-1, 0, 1], repeat=3):
        for angle in [1, -1]:
            if angle == 1 and shift == (0, 0, 0):
                continue
            moved = x * [angle, angle, 1] + np.array(shift) * [30, 30, 40]
            for i, j in product(range(len(x)), repeat=2):
                d = np.linalg.norm(x[i] - moved[j])
                if d > 3.23 + margin:
                    continue
                a, b = kinds[i], kinds[j]
                bound = 2.2
                if a in [1, 2, 4] and b in [1, 2, 4]:
                    bound = max(bound, 3.0)
                if a < 4 and b < 4:
                    bound = max(bound, radii[a] + radii[b])
                penalties.append(max(0, bound + margin - d) ** 2)
                physical.append(max(0, bound - d))
                buffered.append(max(0, bound + margin - d))
    return {
        "sum": sum(penalties) / spec.chain_length,
        "tail": np.mean(sorted(penalties, reverse=True)[:topk]) if penalties else 0,
        "count": sum(v > 0 for v in physical),
        "worst": max(physical, default=0),
        "clearance_count": sum(v > 0 for v in buffered),
        "clearance_worst": max(buffered, default=0),
    }


@pytest.mark.parametrize("margin", [0, 0.1, 0.3])
def test_actual_periodic_scope_matches_complete_lattice_oracle(margin):
    spec, decoded = _fixture(contacts=False, anchor=(3.74, 0.35, 0))
    objective = CrystalObjective(spec, weights={"repulsion_tail": 4}, periodic_repulsion_margin_A=margin)
    _, info = objective({}, decoded)
    expected = oracle(spec, decoded, margin)
    assert info["periodic_repulsion_loss"] == pytest.approx(expected["sum"], abs=1e-12)
    assert info["repulsion_tail_loss"] == pytest.approx(expected["tail"], abs=1e-12)
    assert info["directed_periodic_clashes"] == expected["count"]
    assert info["worst_periodic_overlap_A"] == pytest.approx(expected["worst"], abs=1e-12)
    if margin:
        assert info["directed_periodic_clearance_violations"] == expected["clearance_count"]
        assert info["worst_periodic_clearance_deficit_A"] == pytest.approx(expected["clearance_worst"], abs=1e-12)
    else:
        assert "directed_periodic_clearance_violations" not in info


def test_buffer_includes_new_shell_without_relabeling_physical_collisions():
    spec, decoded = _fixture(contacts=False, anchor=(3.74, 0.35, 0))
    x = spec.master_atoms(decoded).xyz.detach().numpy()
    c0 = spec.master_atoms(decoded).kind.tolist().index(2)
    assert 2 * np.linalg.norm(x[c0, :2]) == pytest.approx(3.28)
    small = list(spec.periodic_pairs(torch.tensor(x), 3.23))
    large = list(spec.periodic_pairs(torch.tensor(x), 3.33))
    assert sum(len(p.i) for p in large) > sum(len(p.i) for p in small)
    _, a = CrystalObjective(spec)({}, decoded)
    _, b = CrystalObjective(spec, periodic_repulsion_margin_A=0.1)({}, decoded)
    assert b["periodic_repulsion_loss"] > a["periodic_repulsion_loss"]
    assert b["directed_periodic_clashes"] == a["directed_periodic_clashes"]
    assert b["worst_periodic_overlap_A"] == a["worst_periodic_overlap_A"]
    assert b["local_geometry_loss"] == a["local_geometry_loss"]


def test_buffer_gradient_matches_independent_lattice_finite_differences():
    spec, decoded = _fixture(contacts=False, anchor=(3.74, 0.35, 0))
    decoded["atom37_coords"].requires_grad_(True)
    objective = CrystalObjective(
        spec, weights={"density": 0, "contact": 0, "local_geometry": 0}, periodic_repulsion_margin_A=0.1
    )
    loss, _ = objective({}, decoded)
    (gradient,) = torch.autograd.grad(loss, decoded["atom37_coords"])
    for residue, slot, axis in [(0, 2, 0), (1, 1, 1), (0, 4, 2), (1, 3, 2)]:
        plus, minus = deepcopy(decoded), deepcopy(decoded)
        with torch.no_grad():
            plus["atom37_coords"][0, residue, slot, axis] += 1e-6
            minus["atom37_coords"][0, residue, slot, axis] -= 1e-6
        numeric = (oracle(spec, plus, 0.1)["sum"] - oracle(spec, minus, 0.1)["sum"]) / 2e-6
        assert float(gradient[0, residue, slot, axis]) == pytest.approx(numeric, abs=1e-7, rel=1e-6)
    assert not gradient[0, 3:].any()
    assert not gradient[..., 5:, :].any()


@pytest.mark.parametrize("bad", [-0.1, True, float("nan"), float("inf"), "0.1", None])
def test_invalid_margin_fails_before_log_creation(tmp_path, bad):
    spec, _ = _fixture()
    with pytest.raises(ValueError, match="finite nonnegative"):
        CrystalObjective(spec, periodic_repulsion_margin_A=bad)
    config, model = factory_config(tmp_path)
    config["terminal_objective_options"] = {"periodic_repulsion_margin_A": bad}
    with pytest.raises(ValueError, match="finite nonnegative"):
        build_controller(config, model, tmp_path / "output")
    assert not (tmp_path / "output/joint_crystal.jsonl").exists()


def test_terminal_option_override_is_separate_from_weights_and_early_phase(tmp_path):
    config, model = factory_config(tmp_path)
    config["terminal_objective_options"] = {"periodic_repulsion_margin_A": 0.1, "tail_topk": 1}
    original = deepcopy(config)
    controller = build_controller(config, model, tmp_path / "output")
    assert config == original
    a, b = controller.objective, controller.terminal_objective
    assert a.weights == b.weights
    assert a.periodic_repulsion_margin_A == 0 and b.periodic_repulsion_margin_A == 0.1
    assert a.tail_topk == 7 and b.tail_topk == 1
    assert a.intrachain_tail_topk == b.intrachain_tail_topk == 2
    assert a.spec is b.spec and a.density is b.density
    record = controller.last_record
    assert record["objective_options"]["periodic_repulsion_margin_A"] == 0
    assert record["effective_terminal_objective_options"]["periodic_repulsion_margin_A"] == 0.1
    assert record["terminal_weight_overrides"] is None
    assert not record["terminal_objective_reuses_sampling"]


@pytest.mark.parametrize("bad", [False, [], {"density": 0}, {"tail_topk": True}])
def test_bad_terminal_options_fail_without_creating_log(tmp_path, bad):
    config, model = factory_config(tmp_path)
    config["terminal_objective_options"] = bad
    with pytest.raises((ValueError, TypeError)):
        build_controller(config, model, tmp_path / "output")
    assert not (tmp_path / "output/joint_crystal.jsonl").exists()


def test_zero_margin_preserves_loss_gradient_and_diagnostics_bitwise():
    spec, decoded = _fixture()
    decoded["atom37_coords"].requires_grad_(True)
    a, ai = CrystalObjective(spec)({}, decoded)
    (ga,) = torch.autograd.grad(a, decoded["atom37_coords"])
    b, bi = CrystalObjective(spec, periodic_repulsion_margin_A=0)({}, decoded)
    (gb,) = torch.autograd.grad(b, decoded["atom37_coords"])
    assert torch.equal(a, b) and torch.equal(ga, gb) and ai == bi
