"""Terminal-state refinement contracts with public synthetic CPU fixtures only."""

import copy
import json
from dataclasses import replace

import pytest
import torch
from test_crystal_controller import AnalyticDecoder, make_batch, quadratic
from test_crystal_geometry import _spec_data
from test_crystal_integration import sampler

from rfproteina.guidance.crystal.controller import JointCrystalController, JointCrystalOptions, _settings
from rfproteina.guidance.crystal.geometry import CrystalSpec


class RecordingDecoder(AnalyticDecoder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seen = []

    def decode(self, state, extra):
        logits = extra["sequence_logits"]
        self.seen.append(
            {
                "state": {key: value.detach().clone() for key, value in state.items()},
                "logits": None if logits is None else logits.detach().clone(),
                "grad_enabled": torch.is_grad_enabled(),
                "ordinary": all(not torch.is_inference(value) for value in state.values()),
                "batch_shape": tuple(extra["batch"]["padding_mask"].shape),
            }
        )
        return super().decode(state, extra)


def fixture(tmp_path, *, steps=3, length=3, model=None, objective=quadratic, **options):
    spec = CrystalSpec.from_dict(_spec_data(length))
    batch = make_batch(length, 6)
    model = model or RecordingDecoder(random_draw=True)
    cfg = JointCrystalOptions(active_steps=(0,), final_refinement_steps=steps, **options)
    ctrl = JointCrystalController(spec, objective, model.decode, model, options=cfg, log_path=tmp_path / "trace.jsonl")
    ctrl.prepare(batch)
    ca = torch.linspace(-0.5, 0.5, length * 3).reshape(length, 3)
    state = {"bb_ca": spec.tie_ca(ca), "local_latents": torch.ones((1, length * 6, 4))}
    return ctrl, state, batch, model


def prime(ctrl, state, batch, logits=None):
    # A last inactive update still supplies the final decoder sequence conditions.
    return ctrl.update(state, state, batch, {k: torch.tensor([0.8]) for k in state}, 1, 2, logits)


def records(ctrl):
    return [json.loads(line) for line in ctrl.log_path.read_text().splitlines()]


@pytest.mark.parametrize("projection", ["master", "consensus"])
def test_disabled_terminal_is_original_projection_without_decode_cache_or_rng(tmp_path, projection):
    ctrl, state, batch, model = fixture(tmp_path, steps=0, ca_projection=projection)
    before = copy.deepcopy(state)
    expected = ctrl.spec.tie_ca(ctrl._clean_master_ca(state["bb_ca"]))
    logits = torch.ones((1, 18, 147))
    rng = torch.get_rng_state().clone()
    prime(ctrl, state, batch, logits)
    result = ctrl.finalize(state, batch)
    assert torch.equal(result["bb_ca"], expected)
    assert result["local_latents"] is state["local_latents"]
    assert model.calls == 0 and ctrl.counters["decoder_calls"] == 0
    assert ctrl._final_sequence_logits is None and not ctrl._final_update_seen
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(state[k], before[k]) for k in state)
    assert [r["event"] for r in records(ctrl)].count("finalization") == 1
    assert not any(r["event"] == "final_refinement" for r in records(ctrl))


@pytest.mark.parametrize("projection", ["master", "consensus"])
def test_multiple_terminal_iterations_use_accepted_state_and_preserve_conditions(tmp_path, projection):
    ctrl, state, batch, model = fixture(tmp_path, steps=3, ca_projection=projection)
    before = copy.deepcopy(state)
    logits = torch.arange(18 * 147, dtype=torch.float32).reshape(1, 18, 147)
    expected_logits = logits.clone()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        state = {k: v.clone() for k, v in state.items()}
        batch = {k: v.clone() for k, v in batch.items()}
        prime(ctrl, state, batch, logits)
        logits.add_(5)  # Cache must not alias an external tensor.
        rng, settings = torch.get_rng_state().clone(), _settings()
        result = ctrl.finalize(state, batch)
        assert settings == _settings() and torch.equal(rng, torch.get_rng_state())
    events = [r for r in records(ctrl) if r["event"] == "final_refinement"]
    assert len(events) == 3 and all(r["accepted"] and r["changed"] for r in events)
    assert [r["iteration"] for r in events] == [0, 1, 2]
    assert all(r["precision"]["settings_restored"] for r in events)
    assert all(r["precision"]["model_metadata_unchanged"] for r in events)
    assert all(r["gradient_ca_norm"] > 0 and r["gradient_latent_norm"] > 0 for r in events)
    assert all(r["alpha_zero_max_coordinate_error_A"] == 0 for r in events)
    assert all(r["after"]["total_loss"] < r["before"]["total_loss"] for r in events)
    for previous, following in zip(events, events[1:], strict=False):
        assert following["baseline_loss"] == pytest.approx(previous["after"]["total_loss"], abs=2e-6)
    assert all(torch.equal(v["logits"], expected_logits) and v["ordinary"] for v in model.seen)
    assert all(torch.equal(state[k], before[k]) for k in state)
    assert not torch.equal(result["bb_ca"], state["bb_ca"])
    assert not torch.equal(result["local_latents"], state["local_latents"])
    assert ctrl.counters["active_steps"] == ctrl.counters["accepted_updates"] == 0
    assert ctrl.counters["final_refinement_steps"] == ctrl.counters["final_refinement_accepted_updates"] == 3
    assert ctrl.counters["final_refinement_nonzero_updates"] == 3
    assert ctrl.counters["final_refinement_decoder_calls"] == sum(r["decoder_calls"] for r in events)
    assert ctrl.counters["decoder_calls"] == model.calls
    assert records(ctrl)[-1]["event"] == "finalization"
    assert sum(r["event"] == "finalization" for r in records(ctrl)) == 1
    delta = (result["bb_ca"] - ctrl.spec.tie_ca(ctrl._clean_master_ca(state["bb_ca"]))) * 10
    net = ctrl.last_record["terminal_net_displacement"]
    assert net["all_frame_ca_max_A"] == pytest.approx(float(delta.norm(dim=-1).max()), abs=1e-6)
    assert net["master_latent_max"] > 0


def test_rejected_terminal_package_stops_and_preserves_projected_state(tmp_path):
    ctrl, state, batch, model = fixture(tmp_path, steps=10, model=RecordingDecoder(jump=True), backtracks=1)
    projected = ctrl.spec.tie_ca(ctrl._clean_master_ca(state["bb_ca"]))
    prime(ctrl, state, batch)
    result = ctrl.finalize(state, batch)
    assert torch.equal(result["bb_ca"], projected)
    assert result["local_latents"] is state["local_latents"]
    assert ctrl.counters["final_refinement_steps"] == 1
    event = next(r for r in records(ctrl) if r["event"] == "final_refinement")
    assert not event["accepted"] and not event["changed"] and event["stop_reason"] == "rejected"
    assert event["decoder_calls"] == model.calls == 4


def test_zero_gradient_is_not_reported_as_progress_and_stops(tmp_path):
    def zero(state, decoded):
        value = state["bb_ca"].sum() * 0 + state["local_latents"].sum() * 0
        return value, {"total_loss": 0.0}

    ctrl, state, batch, _ = fixture(tmp_path, steps=10, objective=zero)
    prime(ctrl, state, batch)
    result = ctrl.finalize(state, batch)
    event = next(r for r in records(ctrl) if r["event"] == "final_refinement")
    assert event["accepted"] and not event["changed"] and event["stop_reason"] == "no_progress"
    assert ctrl.counters["final_refinement_steps"] == 1
    assert ctrl.counters["final_refinement_nonzero_updates"] == 0
    assert result["local_latents"] is state["local_latents"]


def test_prepare_clears_cache_and_requires_new_final_update(tmp_path):
    ctrl, state, batch, _ = fixture(tmp_path)
    logits = torch.ones((1, 18, 147))
    with pytest.raises(RuntimeError, match="final sampling update"):
        ctrl.finalize(state, batch)
    prime(ctrl, state, batch, logits)
    assert ctrl._final_update_seen and torch.equal(ctrl._final_sequence_logits, logits)
    ctrl.prepare(batch)
    assert ctrl._final_sequence_logits is None and not ctrl._final_update_seen
    with pytest.raises(RuntimeError, match="final sampling update"):
        ctrl.finalize(state, batch)
    prime(ctrl, state, batch, None)
    ctrl.finalize(state, batch)
    prime(ctrl, state, batch, logits)
    broken = copy.deepcopy(batch)
    broken["padding_mask"][0, 0] = False
    with pytest.raises(ValueError, match="no padding"):
        ctrl.prepare(broken)
    assert ctrl._final_sequence_logits is None and not ctrl._final_update_seen


def test_exception_restores_outer_precision_rng_and_does_not_claim_completion(tmp_path):
    class FailingDecoder(RecordingDecoder):
        def decode(self, state, extra):
            output = super().decode(state, extra)
            if self.calls == 2:
                raise RuntimeError("intentional alpha-zero failure")
            return output

    ctrl, state, batch, _ = fixture(tmp_path, model=FailingDecoder(random_draw=True))
    prime(ctrl, state, batch)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        settings, rng = _settings(), torch.get_rng_state().clone()
        with pytest.raises(RuntimeError, match="intentional alpha-zero"):
            ctrl.finalize(state, batch)
        assert settings == _settings() and torch.equal(rng, torch.get_rng_state())
    assert not any(r["event"] == "finalization" for r in records(ctrl))


@pytest.mark.parametrize("frame", [0, 1, 5])
def test_trial_bond_guard_identifies_actual_limiting_frame_without_relaxation(tmp_path, frame):
    class DistortedDecoder(RecordingDecoder):
        def decode(self, state, extra):
            output = super().decode(state, extra)
            if self.calls > 2:
                output["atom37_coords"][0, frame * 3 + 1, 2, 0] += 0.2
            return output

    ctrl, state, batch, _ = fixture(tmp_path, steps=1, model=DistortedDecoder(), backtracks=0)
    prime(ctrl, state, batch)
    ctrl.finalize(state, batch)
    event = next(r for r in records(ctrl) if r["event"] == "final_refinement")
    assert not event["accepted"]
    trial = event["trials"][0]
    assert not trial["guards"]["bond_change"] and trial["max_bond_change_A"] > 0.05
    assert trial["max_bond_change_frame"] == frame


@pytest.mark.parametrize("value", [-1, 129, True, 1.0, None])
def test_terminal_iteration_budget_is_strictly_bounded_integer(value):
    with pytest.raises(ValueError, match="final_refinement_steps"):
        JointCrystalOptions(final_refinement_steps=value)


@pytest.mark.parametrize("value", [0, -0.1, float("nan"), float("inf"), True])
def test_terminal_factor_must_be_finite_positive(value):
    with pytest.raises(ValueError, match="final_refinement_factor"):
        JointCrystalOptions(final_refinement_factor=value)


def test_terminal_parameters_compose_independently_of_active_schedule():
    cfg = JointCrystalOptions.from_dict(
        {"active_steps": [5, 59], "final_refinement_steps": 128, "final_refinement_factor": 4}
    )
    assert cfg.final_refinement_steps == 128 and cfg.final_refinement_factor == 4
    assert cfg.multiplier(5, 0.3) == 1 and cfg.multiplier(4, 0.3) == 0
    assert replace(cfg, final_refinement_steps=0).final_refinement_factor == 4


def test_default_terminal_matches_preexisting_native_projection_and_rng(tmp_path):
    first = tmp_path / "default"
    second = tmp_path / "original_finalize"
    ctrl, _, batch, _ = fixture(first, steps=0)
    old, _, _, _ = fixture(second, steps=0)

    def original_finalize(state, batch):
        old._record({"event": "finalization", "atomic_copies_are_exact": False})
        return {**state, "bb_ca": old.spec.tie_ca(old._clean_master_ca(state["bb_ca"])).to(state["bb_ca"].dtype)}

    old.finalize = original_finalize
    fm, args = sampler()
    args.update(batch=batch, n=18)
    start = torch.get_rng_state().clone()
    actual, info = fm.full_simulation(**copy.deepcopy(args), clean_state_transform=ctrl)
    end = torch.get_rng_state().clone()
    torch.set_rng_state(start)
    expected, old_info = fm.full_simulation(**copy.deepcopy(args), clean_state_transform=old)
    assert torch.equal(torch.get_rng_state(), end)
    assert all(torch.equal(actual[key], expected[key]) for key in actual)
    for new, previous in zip(info["trajectory_steps"], old_info["trajectory_steps"], strict=True):
        assert all(torch.equal(new["x_1"][key], previous["x_1"][key]) for key in actual)
    assert ctrl.counters["decoder_calls"] == old.counters["decoder_calls"]


def test_type_change_remains_rejected_and_has_no_comparable_bond_frame(tmp_path):
    class ChangedTypeDecoder(RecordingDecoder):
        def decode(self, state, extra):
            output = super().decode(state, extra)
            if self.calls > 2:
                output["residue_type"][0, 0] += 1
            return output

    ctrl, state, batch, _ = fixture(tmp_path, steps=1, model=ChangedTypeDecoder(), backtracks=0)
    prime(ctrl, state, batch)
    ctrl.finalize(state, batch)
    event = next(r for r in records(ctrl) if r["event"] == "final_refinement")
    assert not event["accepted"] and event["stop_reason"] == "rejected"
    assert not event["trials"][0]["guards"]["same_actual_mask_and_type"]
    assert event["trials"][0]["max_bond_change_frame"] is None


def test_native_sampler_terminal_uses_final_integrated_1200_state_and_last_logits(tmp_path):
    ctrl, _, batch, model = fixture(tmp_path, steps=2, length=200)
    fm, args = sampler()
    calls, post_integration = [], []
    native_step = fm.simulation_step

    def predict(batch, mode, recycle_depth):
        calls.append(1)
        result = {k: {"x_1": 0.7 * v + 0.1} for k, v in batch["x_t"].items()}
        result["sequence"] = {"logits": torch.full((1, 1200, 147), float(len(calls)))}
        return result

    def track_integration(**kwargs):
        result = native_step(**kwargs)
        post_integration.append({k: v.detach().clone() for k, v in result.items()})
        return result

    fm.simulation_step = track_integration
    args.update(batch=batch, n=1200, predict_for_sampling=predict)
    with torch.inference_mode():
        result, info = fm.full_simulation(**args, clean_state_transform=ctrl)
    assert len(calls) == len(post_integration) == 3  # No new flow evaluations at terminal.
    rows = records(ctrl)
    terminal = [r for r in rows if r["event"] == "final_refinement"]
    sampling = [r for r in rows if r["event"] == "step" and r["active"]]
    assert len(terminal) == 2 and len(sampling) == 1
    sampling_calls = ctrl.counters["decoder_calls"] - ctrl.counters["final_refinement_decoder_calls"]
    terminal_baseline = model.seen[sampling_calls]["state"]
    torch.testing.assert_close(
        terminal_baseline["local_latents"], post_integration[-1]["local_latents"], rtol=0, atol=0
    )
    projected = ctrl.spec.tie_ca(ctrl._clean_master_ca(post_integration[-1]["bb_ca"]))
    torch.testing.assert_close(terminal_baseline["bb_ca"], projected, rtol=0, atol=2e-6)
    assert all(torch.equal(r["logits"], info["sequence_logits"]) for r in model.seen[sampling_calls:])
    assert all(r["batch_shape"] == (1, 1200) for r in model.seen)
    assert result["bb_ca"].shape == (1, 1200, 3) and result["local_latents"].shape == (1, 1200, 4)
    assert ctrl.counters["steps"] == 3 and ctrl.counters["active_steps"] == 1
    assert ctrl.counters["final_refinement_steps"] == 2
    assert torch.equal(info["sequence_logits"], torch.full((1, 1200, 147), 3.0))
