"""Equal-weight clean CA projection; synthetic CPU fixtures, no model or GPU."""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_crystal_controller import AnalyticDecoder, make_batch, quadratic
from test_crystal_geometry import _numpy_tied, _spec_data

from rfproteina.guidance.crystal.controller import JointCrystalController, JointCrystalOptions
from rfproteina.guidance.crystal.geometry import CrystalSpec


def _independent_master(ca, data):
    frames = np.asarray(data["frames_A"])
    centers = np.array([frame[:3, :3] @ data["anchor_A"] + frame[:3, 3] for frame in frames])
    blocks = ca.reshape(len(frames), data["chain_length"], 3)
    pulled = [
        (block - (center - centers.mean(0)) / 10) @ frame[:3, :3]
        for block, center, frame in zip(blocks, centers, frames, strict=True)
    ]
    master = np.mean(pulled, axis=0)
    return master - master.mean(0)


def _random_ca(spec, seed=2718):
    return torch.tensor(np.random.default_rng(seed).normal(size=(1, spec.token_count, 3)), dtype=torch.float64)


def test_consensus_is_equal_weight_least_squares_in_existing_anchored_gauge():
    data = _spec_data(length=5)
    spec = CrystalSpec.from_dict(data)
    source = _random_ca(spec)
    master = spec.consensus_master_ca(source)
    projected = spec.tie_ca(master)
    expected = _independent_master(source.numpy(), data)
    np.testing.assert_allclose(master.numpy(), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(projected.numpy(), _numpy_tied(expected, data), atol=1e-12, rtol=0)
    torch.testing.assert_close(master.mean(0), master.new_zeros(3), atol=1e-12, rtol=0)
    torch.testing.assert_close(projected.mean(1), projected.new_zeros((1, 3)), atol=1e-12, rtol=0)
    old = spec.tie_ca(source[0, : spec.chain_length])
    assert (source - projected).square().sum() < (source - old).square().sum()
    tangent = spec.tie_ca(_random_ca(spec, seed=31)[0, : spec.chain_length]) - spec.tie_ca(torch.zeros_like(master))
    residual = source - projected
    assert abs(float((residual * tangent).sum())) < 1e-11
    for scale in (-0.3, 0.1, 1.0):
        assert (source - projected - scale * tangent).square().sum() > residual.square().sum()


@pytest.mark.parametrize("length", [3, 200])
def test_consensus_is_idempotent_and_single_frame_error_is_averaged(length):
    spec = CrystalSpec.from_dict(_spec_data(length))
    master = _random_ca(spec)[0, :length]
    exact = spec.tie_ca(master)
    perturb = torch.zeros_like(master)
    perturb[0] = perturb.new_tensor([0.4, -0.6, 0.2])
    perturb[-1] = -perturb[0]
    noisy = exact.clone()
    rotation = torch.tensor(spec.frames[-1, :3, :3])
    noisy[0, -length:] += perturb @ rotation.T
    averaged = spec.consensus_master_ca(noisy)
    torch.testing.assert_close(averaged, master - master.mean(0) + perturb / 6, atol=1e-12, rtol=0)
    projected = spec.tie_ca(averaged)
    again = spec.tie_ca(spec.consensus_master_ca(projected))
    torch.testing.assert_close(again, projected, atol=1e-12, rtol=0)
    assert projected.shape == (1, 6 * length, 3)


def test_consensus_is_rigid_world_equivariant_and_frame_order_invariant():
    data = _spec_data(length=5)
    spec = CrystalSpec.from_dict(data)
    source = _random_ca(spec)
    expected = spec.tie_ca(spec.consensus_master_ca(source))
    # An arbitrary proper world rotation and origin change; fractional SG
    # translations must be conjugated too, never replaced by a diagonal cell.
    axis = np.array([1.0, 2.0, -0.7])
    axis /= np.linalg.norm(axis)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + np.sin(0.73) * cross + (1 - np.cos(0.73)) * cross @ cross
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, [7.3, -2.4, 1.1]
    moved = copy.deepcopy(data)
    moved_cell = rotation @ spec.cell
    fractional_origin = np.eye(4)
    fractional_origin[:3, 3] = np.linalg.solve(moved_cell, transform[:3, 3])
    moved["cell_A"] = moved_cell.tolist()
    moved["anchor_A"] = (rotation @ spec.anchor + transform[:3, 3]).tolist()
    moved["frames_A"] = (transform @ spec.frames @ np.linalg.inv(transform)).tolist()
    moved["operators_fractional"] = (fractional_origin @ spec.operators @ np.linalg.inv(fractional_origin)).tolist()
    moved_spec = CrystalSpec.from_dict(moved)
    moved_source = source @ torch.tensor(rotation.T)
    actual = moved_spec.tie_ca(moved_spec.consensus_master_ca(moved_source))
    torch.testing.assert_close(actual, expected @ torch.tensor(rotation.T), atol=2e-12, rtol=0)
    # A global raw CA translation is removed by the specified shell gauge.
    shifted = spec.tie_ca(spec.consensus_master_ca(source + source.new_tensor([2, -4, 3])))
    torch.testing.assert_close(shifted, expected, atol=1e-12, rtol=0)
    permutation = [0, 4, 2, 5, 1, 3]
    reordered = copy.deepcopy(data)
    reordered["frames_A"] = [data["frames_A"][i] for i in permutation]
    other = CrystalSpec.from_dict(reordered)
    blocks = source.reshape(6, 5, 3)[permutation].reshape_as(source)
    actual = other.tie_ca(other.consensus_master_ca(blocks)).reshape(6, 5, 3)
    torch.testing.assert_close(actual, expected.reshape(6, 5, 3)[permutation], atol=1e-12, rtol=0)


def test_consensus_gradient_uses_all_frames_without_mutation_or_rng():
    spec = CrystalSpec.from_dict(_spec_data())
    source = _random_ca(spec).requires_grad_(True)
    before, rng = source.detach().clone(), torch.get_rng_state().clone()
    target = torch.tensor([[0.2, -0.1, 0.4], [0.7, 0.3, -0.2], [-0.5, 0.2, 0.6]], dtype=torch.float64)
    loss = (spec.consensus_master_ca(source) * target).sum()
    (actual,) = torch.autograd.grad(loss, source)
    # Independent adjoint of centered inverse-frame averaging.
    centered = target.numpy() - target.numpy().mean(0)
    expected = np.concatenate([centered @ frame[:3, :3].T / 6 for frame in spec.frames])[None]
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-12, rtol=0)
    assert torch.all(actual.reshape(6, -1).norm(dim=1) > 0)
    assert torch.equal(source, before) and torch.equal(torch.get_rng_state(), rng)
    fp32 = source.detach().float()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        amp = spec.consensus_master_ca(fp32)
    assert torch.equal(amp, spec.consensus_master_ca(fp32))
    assert spec.consensus_master_ca(fp32.bfloat16()).dtype == torch.float32


@pytest.mark.parametrize("case", ["batch", "length", "nan", "inf", "integer", "bool", "overflow"])
def test_consensus_rejects_invalid_inputs(case):
    spec = CrystalSpec.from_dict(_spec_data())
    source = _random_ca(spec)
    if case == "batch":
        source = source.repeat(2, 1, 1)
    elif case == "length":
        source = source[:, :-1]
    elif case == "integer":
        source = source.long()
    elif case == "bool":
        source = source.bool()
    elif case == "overflow":
        source = torch.full(source.shape, 3e38, dtype=torch.float32)
    else:
        source[0, 0, 0] = float(case)
    with pytest.raises(ValueError, match="[Cc]onsensus"):
        spec.consensus_master_ca(source)


@pytest.mark.parametrize("value", [None, "", "average", "MASTER", 1, [], float("nan")])
def test_projection_option_rejects_unknown_values(value):
    with pytest.raises(ValueError, match="ca_projection"):
        JointCrystalOptions.from_dict({"ca_projection": value})


class _RecordingDecoder(AnalyticDecoder):
    def decode(self, state, extra):
        if self.calls == 0:
            self.baseline = {k: v.detach().clone() for k, v in state.items()}
            self.gradient_inputs = {k: v.requires_grad for k, v in state.items()}
        return super().decode(state, extra)


def _controller(options, *, jump=False, log_path=None):
    spec = CrystalSpec.from_dict(_spec_data())
    model = _RecordingDecoder(random_draw=True, jump=jump)
    controller = JointCrystalController(spec, quadratic, model.decode, model, options=options, log_path=log_path)
    batch = make_batch(3, 6)
    controller.prepare(batch)
    source = {"bb_ca": _random_ca(spec).float(), "local_latents": torch.ones((1, 18, 4))}
    return controller, source, batch, model


def _update(controller, source, batch, *, step=0):
    return controller.update(source, source, batch, {k: torch.tensor([0.5]) for k in source}, step, 2)


@pytest.mark.parametrize("phase", ["active", "inactive", "finalize"])
def test_default_master_retains_original_projection_and_matches_explicit_master(phase, monkeypatch):
    def forbidden(*args):
        raise AssertionError("Default master must not evaluate consensus")

    monkeypatch.setattr(CrystalSpec, "consensus_master_ca", forbidden)
    implicit = JointCrystalOptions(active_steps=(0,), backtracks=2)
    assert implicit.ca_projection == "master"
    # Preserve pre-existing positional dataclass construction, too.
    assert JointCrystalOptions((0,)).active_steps == (0,)
    outputs = []
    rng = torch.get_rng_state().clone()
    for options in (implicit, replace(implicit, ca_projection="master")):
        controller, source, batch, model = _controller(options)
        torch.set_rng_state(rng)
        old_projection = controller.spec.tie_ca(source["bb_ca"][0, :3])
        if phase == "finalize":
            result = controller.finalize(source, batch)
        else:
            result = _update(controller, source, batch, step=int(phase == "inactive"))
        if phase == "active":
            assert torch.equal(model.baseline["bb_ca"], old_projection)
            assert controller.last_record["accepted"]
        else:
            assert torch.equal(result["bb_ca"], old_projection)
        outputs.append(result)
        assert torch.equal(torch.get_rng_state(), rng)
        assert controller.last_record["ca_projection"] == "master"
    assert outputs[0].keys() == outputs[1].keys()
    assert all(torch.equal(outputs[0][key], outputs[1][key]) for key in outputs[0])


def test_consensus_inactive_and_finalize_project_but_initial_noise_stays_master():
    options = JointCrystalOptions(active_steps=(1,), ca_projection="consensus")
    controller, source, batch, model = _controller(options)
    before = {k: v.clone() for k, v in source.items()}
    expected = controller.spec.tie_ca(controller.spec.consensus_master_ca(source["bb_ca"]))
    old = controller.spec.tie_ca(source["bb_ca"][0, :3])
    assert not torch.allclose(expected, old)
    initial = controller.initialize(source, batch)
    old_noise = old - controller.spec.tie_ca(torch.zeros_like(source["bb_ca"][0, :3]))
    assert torch.equal(initial["bb_ca"], old_noise)
    torch.testing.assert_close(initial["bb_ca"].reshape(6, 3, 3).mean(1), torch.zeros((6, 3)), atol=1e-6, rtol=0)
    inactive = _update(controller, source, batch)
    assert set(inactive) == {"bb_ca"} and torch.equal(inactive["bb_ca"], expected)
    assert not controller.last_record["active"]
    final = controller.finalize(source, batch)
    assert torch.equal(final["bb_ca"], expected)
    assert final["local_latents"] is source["local_latents"]
    assert model.calls == 0 and controller.counters["active_steps"] == 0
    assert controller.last_record["ca_projection"] == "consensus"
    assert all(torch.equal(source[key], before[key]) for key in source)


@pytest.mark.parametrize("reject", [False, True])
def test_consensus_active_uses_one_master_and_joint_package_with_original_guards(reject, tmp_path):
    options = JointCrystalOptions(active_steps=(0,), backtracks=2, ca_projection="consensus")
    path = tmp_path / "consensus.jsonl"
    controller, source, batch, model = _controller(options, jump=reject, log_path=path)
    expected = controller.spec.tie_ca(controller.spec.consensus_master_ca(source["bb_ca"]))
    before = {key: value.clone() for key, value in source.items()}
    rng = torch.get_rng_state().clone()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        source = {key: value.clone() for key, value in source.items()}
        batch = {key: value.clone() for key, value in batch.items()}
        result = _update(controller, source, batch)
    record = controller.last_record
    assert torch.equal(model.baseline["bb_ca"], expected)
    assert model.gradient_inputs == {"bb_ca": True, "local_latents": True}
    assert record["gradient_ca_norm"] > 0 and record["gradient_latent_norm"] > 0
    assert record["alpha_zero_max_coordinate_error_A"] == 0
    assert record["precision"]["settings_restored"] and record["precision"]["model_metadata_unchanged"]
    assert record["accepted"] is not reject
    if reject:
        assert set(result) == {"bb_ca"} and torch.equal(result["bb_ca"], expected)
        assert all(not trial["guards"]["atom_motion"] for trial in record["trials"])
    else:
        assert set(result) == {"bb_ca", "local_latents"}
        assert record["max_ca_shift_A"] > 0 and record["max_latent_shift"] > 0
        assert all(record["trials"][-1]["guards"].values())
        assert record["after"]["total_loss"] < record["before"]["total_loss"]
    assert all(torch.equal(source[key], before[key]) for key in source)
    assert torch.equal(torch.get_rng_state(), rng)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["options"]["ca_projection"] == "consensus"
    assert all(row["ca_projection"] == "consensus" for row in rows[1:])
