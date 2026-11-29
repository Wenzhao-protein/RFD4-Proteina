"""Regression contracts for independently configurable final-state objectives."""

import copy
import json

import numpy as np
import pytest
import torch
from test_crystal_controller import AnalyticDecoder, setup_controller, update

from rfproteina.guidance.crystal.controller import JointCrystalOptions, build_controller
from rfproteina.guidance.crystal.objective import CrystalObjective


def factory_config(tmp_path):
    identity = np.eye(4)
    c2 = np.diag([-1.0, -1.0, 1.0, 1.0])
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "chain_length": 3,
                "cell_A": (np.eye(3) * 40).tolist(),
                "operators_fractional": [identity.tolist(), c2.tolist()],
                "frames_A": [identity.tolist(), c2.tolist()],
                "anchor_A": [4.0, 5.0, 2.0],
            }
        )
    )
    model = AnalyticDecoder()
    model.decode_for_guidance = model.decode
    config = {
        "spec_file": str(spec_path),
        "weights": {"density": 4.0, "repulsion_tail": 4.0, "bond_tail": 20.0},
        "objective_options": {"tail_topk": 7, "intrachain_tail_topk": 2, "geometry_repair_pooling": "grouped"},
        "options": {"active_steps": [0]},
    }
    return config, model


@pytest.mark.parametrize("explicit", [False, True])
def test_default_or_null_reuses_sampling_objective(tmp_path, explicit):
    config, model = factory_config(tmp_path)
    if explicit:
        config["terminal_weights"] = None
    controller = build_controller(config, model, tmp_path / "output")
    assert controller.terminal_objective is None
    source = controller.last_record
    assert source["terminal_objective_reuses_sampling"]
    assert source["effective_terminal_weights"] == controller.objective.weights


@pytest.mark.parametrize("overrides", [{}, {"geometry_repair": 0.25}, {"density": 0.0}])
def test_overrides_merge_effective_weights_without_mutation(tmp_path, overrides):
    config, model = factory_config(tmp_path)
    config["terminal_weights"] = overrides
    original = copy.deepcopy(config)
    controller = build_controller(config, model, tmp_path / "output")
    assert config == original
    primary, terminal = controller.objective, controller.terminal_objective
    assert isinstance(terminal, CrystalObjective) and primary is not terminal
    assert terminal.weights == {**primary.weights, **overrides}
    assert primary.weights["density"] == 4 and primary.weights["geometry_repair"] == 0
    assert terminal.weights["repulsion_tail"] == 4 and terminal.weights["bond_tail"] == 20
    assert terminal.spec is primary.spec and terminal.density is primary.density
    assert terminal.tail_topk == primary.tail_topk == 7
    assert terminal.intrachain_tail_topk == primary.intrachain_tail_topk == 2
    assert terminal.geometry_repair_pooling == primary.geometry_repair_pooling == "grouped"
    source = controller.last_record
    assert source["objective_options"]["intrachain_tail_topk"] == 2
    assert source["terminal_weight_overrides"] == overrides
    assert source["effective_sampling_weights"] == primary.weights
    assert source["effective_terminal_weights"] == terminal.weights


@pytest.mark.parametrize(
    "bad",
    [
        False,
        [],
        "bad",
        {"unknown": 1},
        {"density": True},
        {"density": -1},
        {"density": float("nan")},
        {"density": float("inf")},
        {"density": "1"},
    ],
)
def test_invalid_terminal_override_fails_before_creating_run_log(tmp_path, bad):
    config, model = factory_config(tmp_path)
    config["terminal_weights"] = bad
    with pytest.raises((TypeError, ValueError), match="[Ww]eight"):
        build_controller(config, model, tmp_path / "output")
    assert not (tmp_path / "output/joint_crystal.jsonl").exists()


def test_phase_choice_covers_baseline_gradient_zero_and_every_trial():
    calls = []

    def objective(name, direction):
        def evaluate(state, decoded):
            calls.append(name)
            loss = direction * state["local_latents"].mean() + state["bb_ca"].sum() * 0
            return loss, {"total_loss": float(loss.detach())}

        return evaluate

    controller, state, batch = setup_controller(
        options=JointCrystalOptions(active_steps=(0,), final_refinement_steps=1)
    )
    controller.objective = objective("sampling", 1)
    controller.terminal_objective = objective("terminal", -1)
    first = update(controller, state, batch)
    assert calls and set(calls) == {"sampling"}
    assert controller.last_record["objective_phase"] == "sampling"
    assert first["local_latents"].mean() < state["local_latents"].mean()
    calls.clear()
    events = []
    original_record = controller._record

    def record(event):
        events.append(event)
        original_record(event)

    controller._record = record
    result = controller.finalize({**state, **first}, batch)
    assert calls and set(calls) == {"terminal"}
    terminal = next(e for e in events if e["event"] == "final_refinement")
    assert terminal["objective_phase"] == "terminal"
    assert terminal["accepted"]
    assert result["local_latents"].mean() > first["local_latents"].mean()
    calls.clear()
    controller.prepare(batch)
    update(controller, state, batch)
    assert calls and set(calls) == {"sampling"}  # No cross-batch phase leakage.


def test_zero_final_iterations_does_not_call_terminal_objective():
    controller, state, batch = setup_controller()

    def forbidden(*args):
        raise AssertionError("Disabled terminal refinement must not evaluate its objective")

    controller.terminal_objective = forbidden
    update(controller, state, batch)
    controller.finalize(state, batch)


def test_null_terminal_objective_retains_coordinates_rng_and_decoder_count():
    first, state, batch = setup_controller(options=JointCrystalOptions(active_steps=(0,), final_refinement_steps=2))
    second, _, _ = setup_controller(options=first.options)
    second.terminal_objective = None
    rng = torch.get_rng_state().clone()
    a = first.finalize({**state, **update(first, state, batch)}, batch)
    torch.set_rng_state(rng)
    b = second.finalize({**state, **update(second, state, batch)}, batch)
    assert torch.equal(torch.get_rng_state(), rng)
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert first.counters == second.counters


def test_terminal_exception_does_not_replace_sampling_objective():
    controller, state, batch = setup_controller(
        options=JointCrystalOptions(active_steps=(0,), final_refinement_steps=1)
    )
    primary = controller.objective

    def broken(*args):
        raise RuntimeError("terminal objective failure")

    controller.terminal_objective = broken
    update(controller, state, batch)
    with pytest.raises(RuntimeError, match="terminal objective failure"):
        controller.finalize(state, batch)
    assert controller.objective is primary
    controller.prepare(batch)
    assert update(controller, state, batch)
