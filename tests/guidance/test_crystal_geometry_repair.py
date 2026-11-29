"""Integration checks for optional chemistry repair and per-item acceptance."""

import copy

import pytest
import torch
from test_crystal_chemistry import peptide_fixture
from test_crystal_controller import make_batch, make_spec

from rfproteina.guidance.crystal.controller import JointCrystalController, JointCrystalOptions
from rfproteina.guidance.crystal.objective import CrystalObjective, geometry_repair_loss


class OxygenRotationDecoder(torch.nn.Module):
    """An analytic oxygen rotation keeps all bond lengths constant."""

    def __init__(self):
        super().__init__()
        self.autoencoder = torch.nn.Linear(1, 1, bias=False)
        self.autoencoder.requires_grad_(False)
        self.eval()
        self.template = peptide_fixture(dtype=torch.float32, context=False)

    def decode(self, state, extra):
        template = self.template["atom37_coords"][0].to(state["bb_ca"])
        offsets = (template - template[:, 1:2]).repeat(2, 1, 1)
        xyz = state["bb_ca"][0, :, None] * 10 + offsets
        vector = xyz[:, 4] - xyz[:, 2]
        theta = state["local_latents"][0, :, 0]
        x, y, z = vector.unbind(-1)
        rotated = torch.stack((x, y * theta.cos() - z * theta.sin(), y * theta.sin() + z * theta.cos()), -1)
        xyz = xyz.clone()
        xyz[:, 4] = xyz[:, 2] + rotated
        return {
            "atom37_coords": xyz[None],
            "atom_mask": self.template["atom_mask"].repeat(1, 2, 1),
            "residue_type": self.template["residue_type"].repeat(1, 2),
            "padding_mask": extra["batch"]["padding_mask"],
        }


def setup(*, mode, direction, steps=1):
    model, spec, batch = OxygenRotationDecoder(), make_spec(length=2), make_batch(length=2)
    ca = model.template["atom37_coords"][0, :, 1] / 10
    state = {"bb_ca": spec.tie_ca(ca), "local_latents": torch.full((1, 4, 1), torch.pi / 3)}

    def objective(state, decoded):
        loss = direction * state["local_latents"][0, 0, 0] + state["bb_ca"].sum() * 0
        return loss, {"total_loss": float(loss.detach())}

    controller = JointCrystalController(
        spec,
        objective,
        model.decode,
        model,
        options=JointCrystalOptions(
            active_steps=(0,),
            geometry_quality_guard=mode,
            final_refinement_steps=steps,
            backtracks=2,
            geometry_guard_tolerance=0,
        ),
    )
    controller.prepare(batch)
    return controller, state, batch


def trial(controller, state, batch, *, terminal=False):
    if terminal:
        controller.update(state, state, batch, {k: torch.tensor([0.8]) for k in state}, 1, 2)
        controller.finalize(state, batch)
        # finalize appends a summary, so capture the proposal directly below instead.
    else:
        controller.update(state, state, batch, {k: torch.tensor([0.5]) for k in state}, 0, 2)
    return controller.last_record


def test_angle_worsening_can_pass_old_motion_guards_but_itemwise_guard_rejects():
    old, state, batch = setup(mode="off", direction=-1)
    previous = trial(old, state, batch)
    assert previous["accepted"]
    guarded, state, batch = setup(mode="all", direction=-1)
    before = copy.deepcopy(state)
    result = guarded.update(state, state, batch, {k: torch.tensor([0.5]) for k in state}, 0, 2)
    record = guarded.last_record
    assert not record["accepted"] and set(result) == {"bb_ca"}
    assert all(torch.equal(state[k], before[k]) for k in state)
    for attempt in record["trials"]:
        assert attempt["guards"]["nonincreasing_joint_objective"]
        assert attempt["guards"]["bond_change"] and attempt["guards"]["atom_motion"]
        assert not attempt["guards"]["master_geometry_nonworsening"]
        assert attempt["master_geometry_comparison"]["carbonyl_plane"]["failed_items"] > 0


def test_repair_of_oxygen_geometry_can_be_accepted_without_bond_changes():
    controller, state, batch = setup(mode="all", direction=1)
    record = trial(controller, state, batch)
    assert record["accepted"]
    assert all(record["trials"][-1]["guards"].values())
    assert record["max_latent_shift"] > 0


def test_terminal_mode_does_not_apply_itemwise_guard_to_sampling_but_finalization_does():
    controller, state, batch = setup(mode="terminal", direction=-1)
    record = trial(controller, state, batch)
    assert record["accepted"]
    assert "master_geometry_nonworsening" not in record["trials"][0]["guards"]
    events = []
    native_record = controller._record

    def capture(event):
        events.append(event)
        native_record(event)

    controller._record = capture
    trial(controller, state, batch, terminal=True)
    terminal = next(row for row in events if row["event"] == "final_refinement")
    assert not terminal["accepted"] and terminal["stop_reason"] == "rejected"


def test_disabled_guard_does_not_measure_geometry(monkeypatch):
    from rfproteina.guidance.crystal import chemistry

    def forbidden(*args, **kwargs):
        raise AssertionError("Disabled feature must not measure geometry")

    monkeypatch.setattr(chemistry, "measure_master_geometry", forbidden)
    controller, state, batch = setup(mode="off", direction=-1)
    assert trial(controller, state, batch)["accepted"]


def test_normalized_soft_repair_detects_oxygen_displacement_and_has_finite_gradient():
    spec = make_spec(length=2)
    decoded = peptide_fixture(context=True)
    baseline = geometry_repair_loss(decoded, spec, count=16)
    changed = copy.deepcopy(decoded)
    changed["atom37_coords"][0, 0, 4, 2] += 0.8
    changed["atom37_coords"].requires_grad_(True)
    loss = geometry_repair_loss(changed, spec, count=16)
    assert loss > baseline
    (gradient,) = torch.autograd.grad(loss, changed["atom37_coords"])
    assert bool(torch.isfinite(gradient).all()) and gradient[0, 0, 4].norm() > 0
    assert torch.count_nonzero(gradient[0, 2:]) == 0


def test_zero_repair_weight_retains_scalar_and_gradient_without_calling_helper(monkeypatch):
    import rfproteina.guidance.crystal.objective as module

    spec = make_spec(length=2)
    decoded = peptide_fixture(context=True)
    decoded["atom37_coords"].requires_grad_(True)
    plain = CrystalObjective(spec)
    first, info = plain({}, decoded)
    gradient = torch.autograd.grad(first, decoded["atom37_coords"], retain_graph=True)[0]

    def forbidden(*args, **kwargs):
        raise AssertionError("Disabled repair must not run")

    monkeypatch.setattr(module, "geometry_repair_loss", forbidden)
    second, second_info = CrystalObjective(spec, weights={"geometry_repair": 0})({}, decoded)
    assert torch.equal(first, second) and info == second_info
    assert torch.equal(gradient, torch.autograd.grad(second, decoded["atom37_coords"])[0])


def test_grouped_tail_retains_angle_gradient_when_a_worse_bond_fills_global_topk():
    spec = make_spec(length=2)
    decoded = peptide_fixture(context=True)
    xyz = decoded["atom37_coords"]
    xyz[0, 1, 0, 0] += 8  # Dominant C-N bond defect.
    cn = xyz[0, 1, 0] - xyz[0, 0, 2]
    cn = cn / cn.norm()
    angle = torch.tensor(torch.pi / 36, dtype=xyz.dtype)
    direction = torch.stack(
        (cn[0] * angle.cos() - cn[1] * angle.sin(), cn[0] * angle.sin() + cn[1] * angle.cos(), cn[2])
    )
    xyz[0, 0, 4] = xyz[0, 0, 2] + 1.24 * direction  # O-C-N=5 degrees, unchanged C-O length.
    xyz.requires_grad_(True)
    pooled = geometry_repair_loss(decoded, spec, count=1, pooling="pooled")
    grouped = geometry_repair_loss(decoded, spec, count=1, pooling="grouped")
    pooled_gradient = torch.autograd.grad(pooled, xyz, retain_graph=True)[0]
    grouped_gradient = torch.autograd.grad(grouped, xyz)[0]
    assert torch.count_nonzero(pooled_gradient[0, 0, 4]) == 0
    assert grouped_gradient[0, 0, 4].norm() > 0
    assert bool(torch.isfinite(grouped_gradient).all())


def test_empty_chirality_group_for_all_gly_is_zero_without_nan():
    from rfproteina.encoding import UNIFIED_ATOM37_ENCODING

    decoded = peptide_fixture(context=True)
    decoded["residue_type"].fill_(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"])
    decoded["atom37_coords"][..., 3, :] = torch.nan
    assert torch.isfinite(geometry_repair_loss(decoded, make_spec(length=2), count=16))


@pytest.mark.parametrize("pooling", [None, True, "mean"])
def test_unknown_geometry_pooling_fails_closed(pooling):
    with pytest.raises(ValueError, match="geometry_repair_pooling"):
        CrystalObjective(make_spec(length=2), geometry_repair_pooling=pooling)


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf")])
def test_invalid_repair_weights_rejected(weight):
    with pytest.raises(ValueError, match="weights"):
        CrystalObjective(make_spec(length=2), weights={"geometry_repair": weight})
