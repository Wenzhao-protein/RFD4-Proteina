"""Configuration contracts for opt-in crystal experiments."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rfproteina.guidance.crystal.controller import JointCrystalOptions


def compose_crystal(overrides=()):
    configs = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        return compose(
            config_name="inference",
            overrides=[
                "inference_experiment=inference_crystal_joint",
                "generation.joint_crystal.spec_file=/example/crystal.json",
                *overrides,
            ],
        )


def test_crystal_preset_retains_original_controller_defaults():
    cfg = compose_crystal()
    assert cfg.batch_size == 1
    assert cfg.compile_lengths is None
    assert cfg.inference_backend == "native"
    assert JointCrystalOptions.from_dict(cfg.generation.joint_crystal.options) == JointCrystalOptions()


@pytest.mark.parametrize("steps", [[5, 10, 15, 20], [10, 25, 40, 50]])
def test_crystal_preset_list_selects_only_requested_steps(steps):
    cfg = compose_crystal([f"generation.joint_crystal.options.active_steps={steps}"])
    options = JointCrystalOptions.from_dict(OmegaConf.to_container(cfg.generation.joint_crystal.options))
    assert [step for step in range(60) if options.multiplier(step, 0.99)] == steps
    assert all(options.multiplier(step, 0.99) == 1 for step in steps)


def test_crystal_preset_cadence_and_explicit_list_are_not_silently_mixed():
    cfg = compose_crystal(
        [
            "generation.joint_crystal.options.active_steps=[10,25,40,50]",
            "+generation.joint_crystal.options.every_steps=5",
        ]
    )
    with pytest.raises(ValueError, match="Choose active_steps OR"):
        JointCrystalOptions.from_dict(cfg.generation.joint_crystal.options)


def test_ordinary_inference_does_not_enable_crystal_controller():
    configs = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        cfg = compose(config_name="inference")
    assert cfg.generation.joint_crystal is None


def test_tail_and_terminal_options_compose_without_enabling_defaults():
    default = compose_crystal().generation.joint_crystal
    assert default.weights.repulsion_tail == default.weights.bond_tail == 0
    assert default.options.final_refinement_steps == 0
    cfg = compose_crystal(
        [
            "generation.joint_crystal.weights.repulsion_tail=4",
            "generation.joint_crystal.weights.bond_tail=20",
            "generation.joint_crystal.objective_options.tail_topk=8",
            "generation.joint_crystal.options.final_refinement_steps=64",
            "generation.joint_crystal.options.final_refinement_factor=4",
        ]
    ).generation.joint_crystal
    options = JointCrystalOptions.from_dict(cfg.options)
    assert options.final_refinement_steps == 64 and options.final_refinement_factor == 4
    assert cfg.weights.repulsion_tail == 4 and cfg.weights.bond_tail == 20
    assert cfg.objective_options.tail_topk == 8


def test_geometry_repair_and_guard_compose_without_enabling_defaults():
    default = compose_crystal().generation.joint_crystal
    assert default.weights.geometry_repair == 0
    assert default.options.geometry_quality_guard == "off"
    assert default.objective_options.geometry_repair_pooling == "grouped"
    cfg = compose_crystal(
        [
            "generation.joint_crystal.weights.geometry_repair=4",
            "generation.joint_crystal.options.geometry_quality_guard=terminal",
            "generation.joint_crystal.options.geometry_guard_tolerance=1e-5",
            "generation.joint_crystal.objective_options.geometry_repair_pooling=pooled",
        ]
    ).generation.joint_crystal
    options = JointCrystalOptions.from_dict(cfg.options)
    assert cfg.weights.geometry_repair == 4
    assert options.geometry_quality_guard == "terminal"
    assert options.geometry_guard_tolerance == 1e-5
    assert cfg.objective_options.geometry_repair_pooling == "pooled"


@pytest.mark.parametrize("mode", [True, None, "on", "master"])
def test_geometry_guard_requires_explicit_supported_phase(mode):
    with pytest.raises(ValueError, match="geometry_quality_guard"):
        JointCrystalOptions(geometry_quality_guard=mode)


@pytest.mark.parametrize("epsilon", [-1, 0.01, float("nan"), float("inf"), True])
def test_geometry_guard_tolerance_cannot_be_a_physical_relaxation(epsilon):
    with pytest.raises(ValueError, match="geometry_guard_tolerance"):
        JointCrystalOptions(geometry_guard_tolerance=epsilon)
