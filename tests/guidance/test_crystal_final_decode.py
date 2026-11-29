"""Final formatting must preserve the native default and isolate precision opt-in."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from test_crystal_controller import make_spec, quadratic

from rfproteina.guidance.crystal.controller import JointCrystalController, JointCrystalOptions, _settings
from rfproteina.search.vanilla import VanillaStrategy


class FormattingModel(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.autoencoder = torch.nn.Linear(3, 3, bias=False)
        self.autoencoder.requires_grad_(False)
        self.eval()
        self.fail = fail
        self.calls = []
        self.state = {"bb_ca": torch.ones(1, 6, 3), "local_latents": torch.ones(1, 6, 4)}
        self.logits = torch.ones(1, 6, 147)
        self.inf_cfg = OmegaConf.create({"args": {"nsteps": 1}, "model": {}})
        self.guidance_model = None
        self.joint_crystal_controller = None
        self.device = torch.device("cpu")
        self.fm = SimpleNamespace(full_simulation=self.simulate)

    def simulate(self, **kwargs):
        self.flow_arguments = kwargs
        return self.state, {"sequence_logits": self.logits}

    def preprocess_batch_for_generation(self, batch):
        return batch

    def add_clean_samples(self, batch):
        return batch

    def recycle_depths(self, *args, **kwargs):
        return [0]

    def predict_for_sampling(self, *args, **kwargs):
        raise AssertionError("The synthetic flow does not call a learned model")

    def sample_formatting(self, *, x, ret_mode, batch):
        self.calls.append(
            {
                "state": x,
                "batch": batch,
                "ret_mode": ret_mode,
                "autocast": torch.is_autocast_enabled("cpu"),
                "grad_enabled": torch.is_grad_enabled(),
                "precision": torch.get_float32_matmul_precision(),
            }
        )
        if self.fail:
            raise RuntimeError("formatter failed")
        return {"coors": self.autoencoder(x["bb_ca"]), "random": torch.rand(3)}

    def format_sample_prots_to_atom_arrays(self, sample_prots, batch, **kwargs):
        return [sample_prots]


def configured(mode, *, fail=False):
    model = FormattingModel(fail=fail)
    if mode is not None:
        model.joint_crystal_controller = JointCrystalController(
            make_spec(),
            quadratic,
            lambda *args: None,
            model,
            options=JointCrystalOptions(final_decode_precision=mode),
        )
    return model


def generate(model):
    return VanillaStrategy().generate(
        model, {"coords": torch.zeros(1, 6, 37, 3), "padding_mask": torch.ones(1, 6, dtype=torch.bool)}
    )[0]


@pytest.mark.parametrize("bad", [None, True, "fp32", "mixed", 1])
def test_final_decode_policy_rejects_unknown_values(bad):
    with pytest.raises(ValueError, match="final_decode_precision"):
        JointCrystalOptions(final_decode_precision=bad)


def test_vanilla_native_default_keeps_original_call_and_random_stream():
    plain, attached = configured(None), configured("native")
    attached.load_state_dict(plain.state_dict())
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        rng = torch.get_rng_state().clone()
        a = generate(plain)
        after = torch.get_rng_state().clone()
        torch.set_rng_state(rng)
        b = generate(attached)
        assert torch.equal(after, torch.get_rng_state())
        assert all(torch.equal(a[k], b[k]) for k in a)
        assert a["coors"].dtype == torch.bfloat16
    assert len(plain.calls) == len(attached.calls) == 1
    assert attached.calls[0]["autocast"]
    assert attached.joint_crystal_controller.last_record is None


def test_guidance_export_changes_only_precision_preserving_state_context_and_rng_draws():
    native, matched = configured("native"), configured("guidance")
    matched.load_state_dict(native.state_dict())
    before = {k: v.clone() for k, v in matched.state.items()}
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        settings = _settings()
        rng = torch.get_rng_state().clone()
        a = generate(native)
        after = torch.get_rng_state().clone()
        torch.set_rng_state(rng)
        b = generate(matched)
        assert _settings() == settings
        assert torch.equal(after, torch.get_rng_state())
        assert torch.equal(a["random"], b["random"])
    call = matched.calls[0]
    assert len(matched.calls) == 1 and not call["autocast"] and not call["grad_enabled"]
    assert call["precision"] == "highest" and b["coors"].dtype == torch.float32
    assert call["state"] is matched.state and call["batch"]["sequence_logits"] is matched.logits
    assert all(torch.equal(before[k], matched.state[k]) for k in before)
    record = matched.joint_crystal_controller.last_record
    assert record["event"] == "final_decode" and record["precision"]["settings_restored"]
    assert record["state_dtypes"] == {k: str(v.dtype) for k, v in matched.state.items()}
    assert matched.flow_arguments["n"] == native.flow_arguments["n"] == 6


def test_exception_restores_precision_and_does_not_fall_back_silently():
    model = configured("guidance", fail=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        before = _settings()
        with pytest.raises(RuntimeError, match="formatter failed"):
            generate(model)
        assert _settings() == before
    assert len(model.calls) == 1 and model.joint_crystal_controller.last_record is None


def test_explicit_final_format_disables_grad_without_mutating_input():
    model = configured("guidance")
    model.state["bb_ca"].requires_grad_(True)
    result = model.joint_crystal_controller.format_final_sample(model.state, {})
    assert not result["coors"].requires_grad
    assert model.state["bb_ca"].requires_grad
    assert model.state["bb_ca"].grad is None


def test_native_controller_cannot_accidentally_invoke_matched_formatter():
    model = configured("native")
    with pytest.raises(ValueError, match="final_decode_precision"):
        model.joint_crystal_controller.format_final_sample(model.state, {})
    assert not model.calls


def test_matched_export_rejects_non_fp32_state_without_silent_conversion():
    model = configured("guidance")
    model.state["local_latents"] = model.state["local_latents"].bfloat16()
    with pytest.raises(ValueError, match="implicit casting"):
        model.joint_crystal_controller.format_final_sample(model.state, {})
    assert not model.calls and model.state["local_latents"].dtype == torch.bfloat16
