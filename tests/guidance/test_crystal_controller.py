"""CPU controller contract tests with analytic decoders, not generated proteins."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from atomworks.ml.conditions import C_SEQ

from rfproteina.conditions import C_CRDGRP
from rfproteina.datapipes.schema.proteina import TokenType
from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
from rfproteina.guidance.crystal.controller import (
    JointCrystalController,
    JointCrystalOptions,
    _guard_view,
    _settings,
    proposal_precision,
)
from rfproteina.guidance.crystal.geometry import CrystalSpec


def make_batch(length=3, frames=2):
    n = length * frames
    return {
        "padding_mask": torch.ones((1, n), dtype=torch.bool),
        "is_in_context_conditioning": torch.zeros((1, n), dtype=torch.bool),
        "supports_local_latent": torch.ones((1, n), dtype=torch.bool),
        "token_type": torch.full((1, n), TokenType.PROTEIN),
        "chain_iid": torch.arange(frames).repeat_interleave(length)[None],
        C_SEQ.full_name: torch.full((1, n), UNIFIED_ATOM37_ENCODING.token_to_idx["<M>"]),
        C_CRDGRP.full_name: torch.full((1, n, 37), -1),
    }


def make_spec(length=3):
    identity = np.eye(4)
    c2 = np.diag([-1.0, -1.0, 1.0, 1.0])
    return CrystalSpec.from_dict(
        {
            "chain_length": length,
            "cell_A": (np.eye(3) * 40).tolist(),
            "operators_fractional": [identity.tolist(), c2.tolist()],
            "frames_A": [identity.tolist(), c2.tolist()],
            "anchor_A": [4.0, 5.0, 2.0],
            "gly_index": int(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"]),
        }
    )


class AnalyticDecoder(torch.nn.Module):
    def __init__(self, random_draw=False, jump=False):
        super().__init__()
        self.autoencoder = torch.nn.Linear(1, 1, bias=False)
        self.autoencoder.weight.requires_grad_(False)
        self.eval()
        self.random_draw, self.jump = random_draw, jump
        self.calls = 0

    def decode(self, state, extra):
        self.calls += 1
        ca, z = state["bb_ca"] * 10, state["local_latents"]
        offset = torch.zeros((37, 3), dtype=ca.dtype, device=ca.device)
        offset[0, 0], offset[2, 0], offset[4, 1], offset[3, 2] = -1.45, 1.52, 1.23, 1.53
        # Different directions depend on both CA and independent latent context.
        xyz = ca[:, :, None, :] + offset + z[..., :1, None] * 0.1
        if self.random_draw:
            xyz = xyz + torch.randn_like(xyz) * 0.0001
        if self.jump and self.calls > 2:
            xyz = xyz + xyz.new_tensor([10.0, 0.0, 0.0])
        mask = torch.zeros(xyz.shape[:-1], dtype=torch.bool)
        mask[..., :5] = True
        return {
            "atom37_coords": xyz,
            "atom_mask": mask,
            "residue_type": torch.full(xyz.shape[:2], UNIFIED_ATOM37_ENCODING.token_to_idx["ALA"], dtype=torch.long),
            "padding_mask": extra["batch"]["padding_mask"],
        }


def quadratic(state, decoded):
    value = state["bb_ca"].square().mean() + state["local_latents"].square().mean()
    # Include a true decoded term in both gradients.
    value = value + 0.01 * decoded["atom37_coords"][..., 0, :].square().mean()
    return value, {"total_loss": float(value.detach())}


def setup_controller(options=None, decoder=None):
    spec, batch = make_spec(), make_batch()
    decoder = decoder or AnalyticDecoder()
    controller = JointCrystalController(
        spec, quadratic, decoder.decode, decoder, options=options or JointCrystalOptions(active_steps=(0,))
    )
    controller.prepare(batch)
    clean = {
        "bb_ca": spec.tie_ca(torch.tensor([[0.0, 0.1, 0.2], [0.3, -0.2, 0.1], [-0.4, 0.2, -0.3]])),
        "local_latents": torch.ones((1, 6, 4)),
    }
    return controller, clean, batch


def update(controller, clean, batch):
    return controller.update(
        clean, clean, batch, {k: torch.tensor([0.5]) for k in clean}, 0, 1, torch.zeros((1, 6, 147))
    )


def test_joint_accept_moves_ca_and_z_without_input_or_rng_changes():
    controller, clean, batch = setup_controller(decoder=AnalyticDecoder(random_draw=True))
    before = {k: v.clone() for k, v in clean.items()}
    rng = torch.get_rng_state().clone()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        clean = {k: v.clone() for k, v in clean.items()}
        batch = {k: v.clone() for k, v in batch.items()}
        result = update(controller, clean, batch)
    assert controller.last_record["accepted"]
    assert controller.last_record["after"]["total_loss"] < controller.last_record["before"]["total_loss"]
    assert controller.last_record["gradient_ca_norm"] > 0
    assert controller.last_record["gradient_latent_norm"] > 0
    assert controller.last_record["max_ca_shift_A"] > 0
    assert controller.last_record["max_latent_shift"] > 0
    assert controller.last_record["precision"]["settings_restored"]
    assert controller.last_record["alpha_zero_max_coordinate_error_A"] == 0
    assert torch.equal(rng, torch.get_rng_state())
    for key in clean:
        assert torch.equal(clean[key], before[key])
        assert not torch.equal(result[key], clean[key])


def test_rejected_package_keeps_latents_and_only_hard_projects_ca():
    controller, clean, batch = setup_controller(decoder=AnalyticDecoder(jump=True))
    result = update(controller, clean, batch)
    assert not controller.last_record["accepted"]
    assert set(result) == {"bb_ca"}
    torch.testing.assert_close(result["bb_ca"], controller.spec.tie_ca(clean["bb_ca"][0, :3]))
    assert len(controller.last_record["trials"]) == controller.options.backtracks + 1
    assert all(not row["guards"]["atom_motion"] for row in controller.last_record["trials"])


def test_inactive_projection_does_not_decode_and_initial_noise_has_no_target_offset():
    controller, clean, batch = setup_controller(options=JointCrystalOptions(active_steps=(1,)))
    initial = controller.initialize(clean, batch)
    torch.testing.assert_close(initial["bb_ca"][0, :3].mean(0), torch.zeros(3), atol=1e-7, rtol=0)
    result = controller.update(clean, clean, batch, {k: torch.tensor([0.5]) for k in clean}, 0, 2)
    assert set(result) == {"bb_ca"}
    assert controller.counters["decoder_calls"] == 0
    assert not controller.last_record["active"]
    assert controller.finalize(clean, batch)["local_latents"] is clean["local_latents"]


@pytest.mark.parametrize(
    "case", ["padding", "batch2", "context", "fixed_sequence", "fixed_coords", "chain", "nonprotein", "nolatent"]
)
def test_unsupported_batches_fail_closed(case):
    controller, _, batch = setup_controller()
    if case == "batch2":
        batch = {k: v.repeat(2, *([1] * (v.ndim - 1))) for k, v in batch.items()}
    else:
        key, value = {
            "padding": ("padding_mask", False),
            "context": ("is_in_context_conditioning", True),
            "fixed_sequence": (C_SEQ.full_name, UNIFIED_ATOM37_ENCODING.token_to_idx["ALA"]),
            "fixed_coords": (C_CRDGRP.full_name, 0),
            "chain": ("chain_iid", 9),
            "nonprotein": ("token_type", 999),
            "nolatent": ("supports_local_latent", False),
        }[case]
        batch[key][0, 0] = value
    with pytest.raises(ValueError):
        controller.prepare(batch)


def test_scoped_mask_excludes_virtual_gly_cb_but_requires_real_cb():
    controller, clean, batch = setup_controller()
    decoded = controller.decode_fn(clean, {"batch": batch})
    decoded["residue_type"][0, 0] = controller.gly_index
    decoded["atom37_coords"][0, 0, 3] = torch.nan
    assert torch.isfinite(_guard_view(decoded, 3, 2, controller.gly_index)[0]).all()
    decoded["residue_type"][0, 0] = 0
    with pytest.raises(FloatingPointError):
        _guard_view(decoded, 3, 2, controller.gly_index)
    decoded["atom_mask"][0, 0, 3] = False
    with pytest.raises(ValueError, match="Missing"):
        _guard_view(decoded, 3, 2, controller.gly_index)


@pytest.mark.parametrize("precision", ["medium", "high", "highest"])
@pytest.mark.parametrize("fail", [False, True])
def test_precision_restores_outer_context_on_success_and_exception(precision, fail):
    model = AnalyticDecoder()
    original = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(precision)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            before = _settings()
            try:
                with proposal_precision(model) as record:
                    assert torch.get_float32_matmul_precision() == "highest"
                    assert not torch.is_autocast_enabled("cpu")
                    assert record["inside"]["sdp"] == {
                        "math": True,
                        "flash": False,
                        "mem_efficient": False,
                        "cudnn": False,
                    }
                    if fail:
                        raise KeyboardInterrupt()
            except KeyboardInterrupt:
                assert fail
            assert record["settings_restored"] and record["model_metadata_unchanged"]
            assert before == _settings()
    finally:
        torch.set_float32_matmul_precision(original)


def test_precision_rejects_implicit_cast_and_detects_model_mutation():
    model = AnalyticDecoder()
    model.autoencoder.to(dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="already be FP32"), proposal_precision(model):
        pass
    model.autoencoder.float()
    with pytest.raises(RuntimeError, match="model metadata"), proposal_precision(model), torch.no_grad():
        model.autoencoder.weight.add_(1)


def test_options_validate_actual_time_and_explicit_endpoints():
    cfg = JointCrystalOptions()
    assert cfg.multiplier(5, 0.2) == 0
    assert cfg.multiplier(5, 0.55) == pytest.approx(1)
    assert cfg.multiplier(6, 0.55) == 0
    assert JointCrystalOptions(active_steps=(59,)).multiplier(59, 0.999) == 1
    with pytest.raises(ValueError):
        cfg.multiplier(5, 1)
    with pytest.raises(ValueError):
        JointCrystalOptions.from_dict({"active_steps": [3], "end_t": 0.9})
    with pytest.raises(ValueError):
        replace(cfg, backtracks=-1)


def test_fresh_log_distinguishes_multiple_validated_batches(tmp_path):
    model = AnalyticDecoder()
    path = tmp_path / "joint_crystal.jsonl"
    controller = JointCrystalController(make_spec(), quadratic, model.decode, model, log_path=path)
    for _ in range(2):
        batch = make_batch()
        controller.prepare(batch)
        state = {"bb_ca": torch.zeros((1, 6, 3)), "local_latents": torch.zeros((1, 6, 4))}
        controller.finalize(state, batch)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert sum(row["event"] == "configuration" for row in records) == 1
    assert [row["batch_index"] for row in records if row["event"] == "validated_batch"] == [1, 2]
    assert records[-1]["counters"]["prepared_batches"] == 2
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        JointCrystalController(make_spec(), quadratic, model.decode, model, log_path=path)
    assert path.read_bytes() == original
