"""Component balancing is a proposal, never a new physical acceptance rule."""

import pytest
import torch
from test_crystal_controller import setup_controller, update

from rfproteina.guidance.crystal.controller import JointCrystalOptions, _balanced_component_gradients
from rfproteina.guidance.crystal.objective import CrystalObjective


class Components:
    weights = {"ca": 2.0, "latent": 1.0}

    def component_losses(self, state, decoded):
        parts = {"ca": state["bb_ca"].square().mean(), "latent": state["local_latents"].square().mean()}
        loss = sum(self.weights[k] * v for k, v in parts.items())
        return loss, {"total_loss": float(loss.detach())}, parts

    def __call__(self, state, decoded):
        return self.component_losses(state, decoded)[:2]


@pytest.mark.parametrize("value", [True, None, "rms", 1])
def test_invalid_mode(value):
    with pytest.raises(ValueError, match="gradient_balance"):
        JointCrystalOptions(gradient_balance=value)


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"), "1"])
def test_invalid_floor(value):
    with pytest.raises(ValueError, match="rms_floor"):
        JointCrystalOptions(gradient_balance_rms_floor=value)


def test_terminal_mode_does_not_change_sampling_even_for_generic_objective():
    a, state_a, batch_a = setup_controller()
    b, state_b, batch_b = setup_controller(options=JointCrystalOptions(active_steps=(0,), gradient_balance="terminal"))
    out_a, out_b = update(a, state_a, batch_a), update(b, state_b, batch_b)
    assert all(torch.equal(out_a[k], out_b[k]) for k in out_a)
    assert a.counters == b.counters
    assert "gradient_balance" not in b.last_record


def test_unsupported_objective_fails_before_decoding():
    controller, state, batch = setup_controller(options=JointCrystalOptions(active_steps=(0,), gradient_balance="all"))
    with pytest.raises(TypeError, match="component_losses"):
        update(controller, state, batch)
    assert controller.model.calls == 0


def test_component_api_matches_total_and_derivatives_without_second_decode():
    controller, state, batch = setup_controller()
    state = {k: v.detach().requires_grad_() for k, v in state.items()}
    decoded = controller.model.decode(state, {"batch": batch})
    objective = CrystalObjective(controller.spec, weights={"bond_tail": 1, "intrachain_repulsion_tail": 2})
    original, original_info = objective(state, decoded)
    total, info, parts = objective.component_losses(state, decoded)
    assert torch.equal(total, original) and info == original_info
    reconstructed = sum(objective.weights[name] * part for name, part in parts.items())
    assert torch.equal(reconstructed, total)
    first = torch.autograd.grad(original, tuple(state.values()), retain_graph=True)
    second = torch.autograd.grad(reconstructed, tuple(state.values()))
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert controller.model.calls == 1


def test_balancing_never_amplifies_tiny_component_or_rotates_its_joint_direction():
    ca = torch.tensor([[1.0, 2.0, 0.0], [-1.0, -2.0, 0.0]], requires_grad=True)
    z = torch.ones((1, 2, 4), requires_grad=True)
    parts = {"joint": 1e-6 * (ca.square().sum() + 0.5 * z.square().sum())}
    cfg = JointCrystalOptions()
    gc, gz, record, _, _ = _balanced_component_gradients(parts, {"joint": 3.0}, ca, z, cfg)
    scale = record["terms"]["joint"]["attenuation"]
    assert 0 < scale <= 1
    assert scale == pytest.approx(1, abs=1e-7)
    torch.testing.assert_close(gc, 3 * scale * 2e-6 * ca.detach())
    torch.testing.assert_close(gz, 3 * scale * 1e-6 * z.detach())


def test_disabled_and_zero_constant_terms_do_not_invent_force():
    ca = torch.ones((2, 3), requires_grad=True)
    z = torch.ones((1, 2, 4), requires_grad=True)
    parts = {"disabled": ca.sum(), "constant": torch.tensor(2.0)}
    gc, gz, record, _, _ = _balanced_component_gradients(
        parts, {"disabled": 0, "constant": 1}, ca, z, JointCrystalOptions()
    )
    assert gc.count_nonzero() == gz.count_nonzero() == 0
    assert record["vjp_calls"] == 0


def test_balanced_update_still_decreases_original_scalar_and_uses_existing_decodes():
    ordinary, state, batch = setup_controller()
    balanced, other, other_batch = setup_controller(
        options=JointCrystalOptions(active_steps=(0,), gradient_balance="all")
    )
    ordinary.objective = balanced.objective = Components()
    update(ordinary, state, batch)
    update(balanced, other, other_batch)
    record = balanced.last_record
    assert record["accepted"] and all(record["trials"][-1]["guards"].values())
    assert record["after"]["total_loss"] < record["before"]["total_loss"]
    assert record["gradient_balance"]["vjp_calls"] == 2
    assert record["gradient_balance"]["original_loss_directional_derivative_after_caps"] < 0
    assert ordinary.model.calls == balanced.model.calls == 3
    assert record["max_ca_shift_A"] <= balanced.options.max_ca_shift_A
    assert record["max_latent_shift"] <= balanced.options.max_latent_shift


def test_nonfinite_component_not_silently_zeroed():
    ca = torch.ones((2, 3), requires_grad=True)
    z = torch.ones((1, 2, 4), requires_grad=True)
    parts = {"bad": ca.sum() * float("inf")}
    with pytest.raises(FloatingPointError, match="component"):
        _balanced_component_gradients(parts, {"bad": 1}, ca, z, JointCrystalOptions())


def test_conflicting_balanced_direction_cannot_bypass_original_scalar_guard():
    class Conflict(Components):
        weights = {"small": 10.0, "large": 1.0}

        def component_losses(self, state, decoded):
            z = state["local_latents"].sum()
            parts = {"small": z, "large": -100 * z}
            loss = sum(self.weights[k] * v for k, v in parts.items())
            return loss, {"total_loss": float(loss.detach())}, parts

    controller, state, batch = setup_controller(options=JointCrystalOptions(active_steps=(0,), gradient_balance="all"))
    controller.objective = Conflict()
    update(controller, state, batch)
    record = controller.last_record
    assert record["gradient_balance"]["original_loss_directional_derivative_after_caps"] > 0
    assert not record["accepted"]
    assert all(not trial["guards"]["nonincreasing_joint_objective"] for trial in record["trials"])


def test_terminal_balancing_uses_terminal_objective_and_weights():
    controller, state, batch = setup_controller(
        options=JointCrystalOptions(active_steps=(0,), gradient_balance="terminal", final_refinement_steps=1)
    )
    controller.objective = Components()
    terminal = Components()
    terminal.weights = {"ca": 0.25, "latent": 8.0}
    controller.terminal_objective = terminal
    sampling = update(controller, state, batch)
    assert "gradient_balance" not in controller.last_record
    records = []
    original_record = controller._record

    def capture(record):
        original_record(record)
        records.append(record)

    controller._record = capture
    controller.finalize({**state, **sampling}, batch)
    refinement = next(record for record in records if record["event"] == "final_refinement")
    assert refinement["objective_phase"] == "terminal"
    assert refinement["accepted"]
    assert {name: item["weight"] for name, item in refinement["gradient_balance"]["terms"].items()} == terminal.weights
