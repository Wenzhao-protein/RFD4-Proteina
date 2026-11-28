"""Public sampler integration without a network/checkpoint or GPU."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from test_crystal_controller import AnalyticDecoder, make_batch, quadratic

from rfproteina.flow_matching.product_space_flow_matcher import ProductSpaceFlowMatcher
from rfproteina.guidance.crystal.controller import (
    JointCrystalController,
    JointCrystalOptions,
    validate_sampling_mode,
)
from rfproteina.guidance.crystal.geometry import CrystalSpec


def sampler(latent_dim=4):
    fm = ProductSpaceFlowMatcher(
        OmegaConf.create(
            {
                "product_flowmatcher": {
                    "bb_ca": {"dim": 3, "guidance_enabled": True},
                    "local_latents": {"dim": latent_dim, "guidance_enabled": True},
                }
            }
        )
    )
    model_args = {
        mode: {
            "schedule": {"mode": "uniform", "p": 1.0},
            "gt": {"mode": "ode", "p": 1.0, "clamp_val": None},
            "simulation_step_params": {
                "sampling_mode": "vf",
                "sc_scale_noise": 0.0,
                "t_lim_ode": 0.95,
                "t_lim_ode_below": 0.02,
                "center_every_step": False,
            },
        }
        for mode in fm.data_modes
    }

    def predict(batch, mode, recycle_depth):
        return {name: {"x_1": 0.7 * tensor + 0.1} for name, tensor in batch["x_t"].items()}

    return fm, {
        "batch": make_batch(),
        "predict_for_sampling": predict,
        "recycle_depths": [0, 0, 0],
        "nsteps": 3,
        "nsamples": 1,
        "n": 6,
        "sampling_model_args": model_args,
        "device": torch.device("cpu"),
        "save_trajectory_every": 1,
    }


def test_default_off_exact_output_and_rng_equivalence():
    fm, args = sampler()
    torch.manual_seed(173)
    initial_rng = torch.get_rng_state().clone()
    omitted, info1 = fm.full_simulation(**copy.deepcopy(args))
    rng1 = torch.get_rng_state().clone()
    torch.set_rng_state(initial_rng)
    explicit, info2 = fm.full_simulation(**copy.deepcopy(args), clean_state_transform=None)
    assert torch.equal(rng1, torch.get_rng_state())
    for name in omitted:
        assert torch.equal(omitted[name], explicit[name])
    for a, b in zip(info1["trajectory_steps"], info2["trajectory_steps"], strict=True):
        assert all(torch.equal(a["x_1"][name], b["x_1"][name]) for name in omitted)


def test_importing_public_sampler_does_not_import_experimental_controller():
    # A fresh process detects import-side effects hidden by this test module's imports.
    code = "import sys; import rfproteina.flow_matching.product_space_flow_matcher; assert 'rfproteina.guidance.crystal.controller' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_clean_override_updates_public_velocity_including_cfg_slot():
    fm, args = sampler()
    seen = []
    native_step = fm.simulation_step

    class ShiftClean:
        def prepare(self, batch):
            pass

        def initialize(self, state, batch):
            return state

        def finalize(self, state, batch):
            return state

        def update(self, clean, **kwargs):
            return {name: value + 0.23 for name, value in clean.items()}

    def checking_step(**kwargs):
        for mode, values in kwargs["nn_out"].items():
            expected = (values["x_1"] - kwargs["x_t"][mode]) / (1 - kwargs["t"][mode][..., None, None] + 1e-5)
            torch.testing.assert_close(values["v"], expected, rtol=0, atol=0)
            torch.testing.assert_close(values["v_guided"], expected, rtol=0, atol=0)
        seen.append(1)
        return native_step(**kwargs)

    fm.simulation_step = checking_step
    fm.full_simulation(**args, clean_state_transform=ShiftClean())
    assert len(seen) == 3


@pytest.mark.parametrize(
    "case", ["backend", "batch", "search", "guidance", "partial", "fraction", "inverse", "coupled", "cfg"]
)
def test_config_modes_rejected_before_controller_construction(case):
    config = {"backend": "native", "batch_size": 1, "search": None, "guidance": None, "args": {}}
    if case in ("backend", "batch", "search", "guidance"):
        key, value = {
            "backend": ("backend", "bioir"),
            "batch": ("batch_size", 2),
            "search": ("search", object()),
            "guidance": ("guidance", object()),
        }[case]
        config[key] = value
    else:
        key, value = {
            "partial": ("partial_t_backbone", 0.5),
            "fraction": ("partial_trajectory_fraction_steps", 0.5),
            "inverse": ("inverse_folding", True),
            "coupled": ("couple_partial_t", True),
            "cfg": ("guidance_w", 2),
        }[case]
        config["args"][key] = value
    with pytest.raises(ValueError, match="native full vanilla batch1"):
        validate_sampling_mode(**config)


@pytest.mark.parametrize("ca_projection", ["master", "consensus"])
def test_full_1200_token_six_frame_controller_and_native_sampler_contract(tmp_path, ca_projection):
    # The decoder here is analytic. This checks shape/masks/flow wiring, not AE scaling or quality.
    from rfproteina.encoding import UNIFIED_ATOM37_ENCODING

    frames = []
    for i in range(6):
        matrix = np.eye(4)
        matrix[0, 3] = 40 * i
        frames.append(matrix.tolist())
    spec = CrystalSpec.from_dict(
        {
            "chain_length": 200,
            "cell_A": (np.eye(3) * 40).tolist(),
            "operators_fractional": [np.eye(4).tolist()],
            "frames_A": frames,
            "anchor_A": [1, 2, 3],
            "gly_index": int(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"]),
        }
    )
    model = AnalyticDecoder()
    ctrl = JointCrystalController(
        spec,
        quadratic,
        model.decode,
        model,
        options=JointCrystalOptions(active_steps=(0,), backtracks=1, ca_projection=ca_projection),
        log_path=tmp_path / "joint_crystal.jsonl",
    )
    fm, args = sampler(latent_dim=32)
    args.update(batch=make_batch(200, 6), n=1200, nsteps=1, recycle_depths=[0])
    result, _ = fm.full_simulation(**args, clean_state_transform=ctrl)
    assert result["bb_ca"].shape == (1, 1200, 3)
    assert result["local_latents"].shape == (1, 1200, 32)
    torch.testing.assert_close(result["bb_ca"], spec.tie_ca(result["bb_ca"][0, :200]), atol=2e-6, rtol=0)
    assert ctrl.counters["active_steps"] == 1
    assert ctrl.counters["decoder_calls"] >= 3
    assert ctrl.last_record["event"] == "finalization"
    assert ctrl.last_record["counters"] == ctrl.counters
    records = [json.loads(line) for line in ctrl.log_path.read_text().splitlines()]
    active = [row for row in records if row["event"] == "step" and row["active"]]
    assert len(active) == 1 and active[0]["precision"]["settings_restored"]
    assert active[0]["ca_projection"] == ctrl.last_record["ca_projection"] == ca_projection


def test_documented_cli_composes_from_null_and_public_example_validates():
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    overrides = [
        "inputs=/example/six_chains_200.cif",
        "out_dir=/example/new_crystal_run",
        "batch_size=1",
        "num_replicates=1",
        "compile_lengths=null",
        "inference_backend=native",
        "+generation.joint_crystal.spec_file=/example/crystal.json",
        "+generation.joint_crystal.density_file=/example/density.npz",
        "+generation.joint_crystal.options.every_steps=5",
        "+generation.joint_crystal.options.start_t=0.2",
        "+generation.joint_crystal.options.end_t=0.9",
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        cfg = compose(config_name="inference", overrides=overrides)
    assert cfg.generation.joint_crystal.spec_file == "/example/crystal.json"
    options = JointCrystalOptions.from_dict(cfg.generation.joint_crystal.options)
    assert options.every_steps == 5 and options.start_t == 0.2 and options.end_t == 0.9
    assert not cfg.generation.args.inverse_folding
    validate_sampling_mode(
        backend=cfg.inference_backend, batch_size=cfg.batch_size, search=None, guidance=None, args=cfg.generation.args
    )
    spec = CrystalSpec.from_dict(json.loads((root / "docs/examples/joint-crystal/p4222_schematic.json").read_text()))
    assert spec.chain_length == 200 and spec.frame_count == 6 and spec.token_count == 1200
