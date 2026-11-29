"""Opt-in CPU checks using a trusted local released AE, never a flow sampler.

Set RFD4_REAL_AE_CKPT to a trusted Lightning AE checkpoint. Deserialization uses
weights_only=False, so do not use untrusted checkpoints. Without that variable
these tests skip. RFD4_REAL_AE_REPORT optionally writes a diagnostic JSON outside
the source checkout. No checkpoint, private geometry, or generated design is
part of this test: two synthetic 16-token chains use the public batch schema.
"""

import hashlib
import importlib.metadata
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not os.environ.get("RFD4_REAL_AE_CKPT"), reason="opt-in: set RFD4_REAL_AE_CKPT to a trusted local AE"
)


def _ordinary(value):
    """Materialize the public collator's inference tensors before autograd."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {key: _ordinary(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_ordinary(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_ordinary(item) for item in value)
    return value


def _parameter_signature(model):
    return [(name, parameter._version, parameter.requires_grad) for name, parameter in model.named_parameters()]


@pytest.fixture(scope="module")
def real_ae(tmp_path_factory):
    from atomworks.ml.conditions import C_SEQ
    from omegaconf import OmegaConf

    from rfproteina.conditions import C_CRDGRP
    from rfproteina.datapipes.collate import collate_batch
    from rfproteina.datapipes.schema.proteina import SPECS, ProteinaDataSample, TokenType
    from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
    from rfproteina.partial_autoencoder.autoencoder import AutoEncoder
    from rfproteina.proteina import Proteina

    encoding = UNIFIED_ATOM37_ENCODING
    checkpoint = Path(os.environ["RFD4_REAL_AE_CKPT"]).expanduser()
    assert checkpoint.is_file(), f"Checkpoint does not exist: {checkpoint}"
    work = tmp_path_factory.mktemp("real-crystal-ae")
    threads_before = torch.get_num_threads()
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    torch.set_num_threads(2)
    report = {
        "scope": "CPU released AE/native formatter, two synthetic 16-token chains; no flow or design",
        "device": "cpu",
        "threads": 2,
        "checkpoint": {"path": str(checkpoint), "bytes": checkpoint.stat().st_size},
        "test_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input": "entirely synthetic public ProteinaDataSample; two 16-token chains",
        "torch": torch.__version__,
        "atomworks": importlib.metadata.version("atomworks"),
        "checks": {},
    }
    source_root = Path(__file__).resolve().parents[2]
    report["public_source_sha256"] = {
        name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
        for name in (
            "src/rfproteina/guidance/crystal/controller.py",
            "src/rfproteina/guidance/crystal/geometry.py",
            "src/rfproteina/guidance/crystal/objective.py",
            "src/rfproteina/proteina.py",
            "src/rfproteina/partial_autoencoder/autoencoder.py",
            "src/rfproteina/partial_autoencoder/decoder.py",
        )
    }
    with torch.random.fork_rng(devices=[]):
        try:
            torch.manual_seed(101)
            np.random.seed(101)
            random.seed(101)
            print("REAL_AE_PHASE: building public synthetic batch", flush=True)
            with torch.inference_mode():
                features = {
                    name: torch.full(
                        tuple(32 if d == "I" else int(d) for d in dimensions.split()), default, dtype=dtype
                    )
                    for name, (dtype, default, dimensions) in SPECS.items()
                }
                chain = torch.arange(32) // 16
                index = torch.arange(32)
                same_chain = chain[:, None] == chain[None, :]
                separation = (index[:, None] - index[None, :]).abs()
                for name in ("chain_iid", "molecule_iid", "molecule_entity_id"):
                    features[name] = chain.to(features[name].dtype)
                features["tok_idx"] = index.to(features["tok_idx"].dtype)
                features["token_type"].fill_(TokenType.PROTEIN)
                features["supports_local_latent"].fill_(True)
                features["residue_type"].fill_(encoding.token_to_idx["ALA"])
                features["bond_mask"] = same_chain & (separation == 1)
                features["bond_order"] = features["bond_mask"].to(features["bond_order"].dtype)
                features["token_bond_path_length"] = torch.where(same_chain, separation, 0).to(
                    features["token_bond_path_length"].dtype
                )
                features["canonical_polymer_ordering"] = (
                    (index[:, None] - index[None, :]).sign() * features["bond_mask"]
                ).to(features["canonical_polymer_ordering"].dtype)
                native = collate_batch([{"example_id": "synthetic-crystal-cpu", "feats": features}], ProteinaDataSample)
            with torch.inference_mode(False):
                batch = _ordinary(dict(native))
            assert batch["padding_mask"].shape == (1, 32)
            assert bool(batch["padding_mask"].all())
            assert not bool(batch["is_in_context_conditioning"].any())
            assert bool(batch["supports_local_latent"].all())
            assert bool((batch[C_SEQ.full_name] == encoding.token_to_idx["<M>"]).all())
            assert bool((batch[C_CRDGRP.full_name] < 0).all())
            assert torch.unique(batch["chain_iid"], return_counts=True)[1].tolist() == [16, 16]

            print("REAL_AE_PHASE: loading trusted local checkpoint on CPU", flush=True)
            ae = AutoEncoder.load_from_checkpoint(
                str(checkpoint), map_location="cpu", strict=True, weights_only=False, store_dir=str(work / "ae")
            ).eval()
            ae.requires_grad_(False)

            class NativeFormatter(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.autoencoder = ae
                    self.inf_cfg = OmegaConf.create({"args": {"condition_decoder_on_sequence_prediction": True}})

                def decode(self, state, extra=None):
                    extra = extra or {}
                    supplied = {**extra.get("batch", batch), "sequence_logits": extra.get("sequence_logits", logits)}
                    return Proteina._format_sample_local_latents(self, state, "coors37_n_aatype", supplied)

                def sample_formatting(self, *, x, ret_mode, batch):
                    return Proteina._format_sample_local_latents(self, x, ret_mode, batch)

            model = NativeFormatter().eval()
            index = torch.arange(16, dtype=torch.float32)
            # Analytic helix in nanometers; these are not experimental/design coordinates.
            master = torch.stack((0.23 * torch.cos(1.75 * index), 0.23 * torch.sin(1.75 * index), 0.15 * index), -1)
            master = master - master.mean(0)
            rotation = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))
            ca = torch.cat((master, master @ rotation.T + torch.tensor([2.4, 0.0, 0.0])), 0)[None]
            latent = torch.randn(1, 32, ae.latent_dim) * 0.15
            logits = torch.full((1, 32, encoding.n_tokens), -5.0)
            logits[..., encoding.token_to_idx["ALA"]] = 5.0
            state = {"bb_ca": ca, "local_latents": latent}
            report.update(tokens=32, frames=2, latent_dim=ae.latent_dim, sequence_classes=encoding.n_tokens)
            yield SimpleNamespace(
                model=model, batch=batch, state=state, logits=logits, encoding=encoding, report=report
            )
        finally:
            np.random.set_state(numpy_rng)
            random.setstate(python_rng)
            torch.set_num_threads(threads_before)
            if destination := os.environ.get("RFD4_REAL_AE_REPORT"):
                path = Path(destination)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print("REAL_AE_REPORT: " + json.dumps(report, sort_keys=True), flush=True)


def test_real_ae_native_formatter_and_units(real_ae):
    context = real_ae
    with torch.no_grad():
        decoded = context.model.decode(context.state)
    assert decoded["coors"].shape == (1, 32, 37, 3)
    assert bool(decoded["padding_mask"].all())
    assert bool(torch.isfinite(decoded["coors"][decoded["atom_mask"]]).all())
    assert bool((decoded["residue_type"] == context.encoding.token_to_idx["ALA"]).all())
    assert bool(decoded["atom_mask"][..., 1].all())
    # Public formatter outputs angstroms; its input CA coordinates are nanometers.
    error = (decoded["coors"][..., 1, :] - 10.0 * context.state["bb_ca"]).abs().max().item()
    assert error < 1e-5
    context.report["checks"]["native_formatter"] = {"passed": True, "CA_max_error_A": error}


def test_real_ae_exact_copy_loss_backpropagates_to_ca_and_latent(real_ae):
    context = real_ae
    state = {key: value.detach().clone().requires_grad_(True) for key, value in context.state.items()}
    before = _parameter_signature(context.model)
    decoded = context.model.decode(state)
    # Master backbone and actual CB only. Atom37 O is slot4, CB slot3.
    slots = [0, 1, 2, 4, 3]
    mask = decoded["atom_mask"][0, :16, slots]
    assert bool(mask.any())
    master = decoded["coors"][0, :16, slots][mask]
    rotation = torch.diag(master.new_tensor([-1.0, -1.0, 1.0]))
    mate = master @ rotation.T + master.new_tensor([24.0, 0.0, 0.0])
    # Smooth diagnostic scalar, not an interface/clash acceptance criterion.
    distance = torch.cdist(master, mate)
    loss = (distance - 20.0).square().mean()
    gradients = torch.autograd.grad(loss, (state["bb_ca"], state["local_latents"]))
    for gradient in gradients:
        assert bool(torch.isfinite(gradient).all())
        assert gradient.norm().item() > 0
    assert _parameter_signature(context.model) == before
    assert all(parameter.grad is None for parameter in context.model.parameters())
    context.report["checks"]["actual_decoder_backward"] = {
        "passed": True,
        "loss_A2": loss.detach().item(),
        "gradient_norms": [gradient.norm().item() for gradient in gradients],
        "scope": "two exact coordinate copies; both pair endpoints depend on master; no crystal pass claim",
    }


def test_real_ae_alpha_zero_preserves_atoms_masks_and_inputs(real_ae):
    context = real_ae
    original = {key: value.clone() for key, value in context.state.items()}
    before = _parameter_signature(context.model)
    with torch.no_grad():
        baseline = context.model.decode(context.state)
    zero_state = {key: (value + 0.0 * torch.ones_like(value)).requires_grad_(True) for key, value in original.items()}
    zero = context.model.decode(zero_state)
    for key in ["atom_mask", "padding_mask", "residue_type"]:
        assert torch.equal(baseline[key], zero[key])
    error = (baseline["coors"] - zero["coors"]).abs().max().item()
    assert error == 0.0
    assert all(torch.equal(context.state[key], value) for key, value in original.items())
    assert _parameter_signature(context.model) == before
    assert not context.model.training
    context.report["checks"]["alpha_zero"] = {"passed": True, "max_atom_error_A": error}


def _joint_controller_trial(real_ae, *, small_step=False, geometry=False, balance=False):
    from rfproteina.guidance.crystal.controller import JointCrystalController, JointCrystalOptions
    from rfproteina.guidance.crystal.geometry import CrystalSpec
    from rfproteina.guidance.crystal.objective import CrystalObjective, DensityField

    context = real_ae
    identity = np.eye(4)
    fractional = np.diag([-1.0, -1.0, 1.0, 1.0])
    fractional[0, 3] = 0.5
    cartesian = fractional.copy()
    cartesian[0, 3] = 24.0
    spec = CrystalSpec(
        chain_length=16,
        cell_A=np.eye(3) * 48.0,
        operators_fractional=[identity, fractional],
        frames_A=[identity, cartesian],
        anchor_A=[0.0, 0.0, 0.0],
        gly_index=int(context.encoding.token_to_idx["GLY"]),
        contacts_A=[cartesian],
    )
    z, y, x = np.meshgrid(*(np.arange(-16.0, 17.0, 4.0) for _ in range(3)), indexing="ij")
    density = DensityField(
        np.sqrt(x * x + y * y + z * z) - 12.0,
        [-16.0] * 3,
        [4.0] * 3,
        [[-3.0, 0.0, -5.0], [3.0, 0.0, 5.0], [0.0, 4.0, 0.0]],
    )

    def decode(state, extra):
        native = context.model.decode(state, extra)
        return {
            "atom37_coords": native["coors"],
            **{key: native[key] for key in ("atom_mask", "residue_type", "padding_mask")},
        }

    controller = JointCrystalController(
        spec,
        CrystalObjective(spec, density=density, weights={"geometry_repair": 4.0} if geometry else None),
        decode,
        context.model,
        options=JointCrystalOptions(
            active_steps=(0,),
            backtracks=2,
            geometry_quality_guard="all" if geometry else "off",
            gradient_balance="all" if balance else "off",
            **({"ca_step_size": 1e-6, "latent_step_size": 1e-6} if small_step else {}),
        ),
    )
    controller.prepare(context.batch)
    rng = torch.get_rng_state().clone()
    before = {key: value.clone() for key, value in context.state.items()}
    # Exercise the same inference-mode boundary as a sampler without running one.
    with torch.inference_mode():
        result = controller.update(
            context.state,
            context.state,
            context.batch,
            t={"bb_ca": torch.tensor(0.5), "local_latents": torch.tensor(0.5)},
            step=0,
            nsteps=1,
            sequence_logits=context.logits,
        )
    record = controller.last_record
    assert controller.counters["active_steps"] == 1
    assert 1 <= len(record["trials"]) <= 3
    assert record["alpha_zero_max_coordinate_error_A"] <= 1e-5
    assert record["gradient_ca_norm"] > 0 and record["gradient_latent_norm"] > 0
    assert record["precision"]["settings_restored"]
    assert not record["precision"]["model_cast_performed"]
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(context.state[key], value) for key, value in before.items())
    assert all(bool(torch.isfinite(value).all()) for value in result.values())
    if record["accepted"]:
        assert all(record["trials"][-1]["guards"].values())
    if small_step and not geometry:
        assert record["accepted"]
        assert controller.counters["nonzero_updates"] == 1
        assert record["max_ca_shift_A"] > 0 and record["max_latent_shift"] > 0
        assert record["trials"][-1]["max_atom_shift_A"] > 0
        assert record["trials"][-1]["loss"] < record["baseline_loss"]
        assert not torch.equal(result["local_latents"], context.state["local_latents"])
    if geometry:
        assert "geometry_repair_loss" in record["before"]
        assert record["before"]["geometry_repair_loss"] > 0
        assert all("master_geometry_nonworsening" in trial["guards"] for trial in record["trials"])
        assert all(trial["master_geometry_comparison"] is not None for trial in record["trials"])
    key = (
        "joint_controller_geometry"
        if geometry
        else ("joint_controller_small_step" if small_step else "joint_controller")
    )
    if balance:
        key += "_gradient_balance"
        details = record["gradient_balance"]
        assert details["vjp_calls"] > 1
        assert all(0 < item["attenuation"] <= 1 for item in details["terms"].values())
        assert np.isfinite(details["original_loss_directional_derivative_after_caps"])
        assert controller.counters["decoder_calls"] == 2 + len(record["trials"])
    context.report["checks"][key] = {
        "passed": True,
        "counters": controller.counters,
        "record": record,
        "scope": "synthetic two-frame CPU trial; acceptance is not biological or crystal quality",
    }


def test_real_ae_joint_controller_bounded_trial(real_ae):
    _joint_controller_trial(real_ae)


def test_real_ae_joint_controller_accepts_finite_small_step(real_ae):
    _joint_controller_trial(real_ae, small_step=True)


def test_real_ae_component_gradient_balance(real_ae):
    _joint_controller_trial(real_ae, balance=True)


def test_real_ae_component_gradient_balance_small_step(real_ae):
    _joint_controller_trial(real_ae, balance=True, small_step=True)


def test_real_ae_geometry_loss_and_per_item_guard_run_with_both_gradients(real_ae):
    _joint_controller_trial(real_ae, small_step=True, geometry=True)


def test_real_ae_guidance_precision_export_preserves_actual_formatter_outputs(real_ae):
    from test_crystal_controller import make_spec

    from rfproteina.guidance.crystal.controller import (
        JointCrystalController,
        JointCrystalOptions,
        _settings,
        proposal_precision,
    )

    context = real_ae
    supplied = {**context.batch, "sequence_logits": context.logits}
    controller = JointCrystalController(
        make_spec(length=16),
        lambda *args: None,
        lambda *args: None,
        context.model,
        options=JointCrystalOptions(final_decode_precision="guidance"),
    )
    original = {key: value.clone() for key, value in context.state.items()}
    with proposal_precision(context.model), torch.inference_mode(False):
        reference = context.model.decode(context.state, {"batch": context.batch, "sequence_logits": context.logits})
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        precision = _settings()
        actual = controller.format_final_sample(context.state, supplied)
        assert _settings() == precision
    assert actual.keys() == reference.keys()
    for key in ("residue_type", "atom_mask", "padding_mask"):
        assert torch.equal(actual[key], reference[key])
    error = float((actual["coors"] - reference["coors"]).abs().max())
    assert error <= 1e-5
    assert all(torch.equal(original[key], context.state[key]) for key in original)
    assert not actual["coors"].requires_grad
    context.report["checks"]["guidance_precision_export"] = {
        "passed": True,
        "max_coordinate_difference_A": error,
        "mask_and_type_exact": True,
        "input_unchanged": True,
        "precision_receipt": controller.last_record["precision"],
        "scope": "Real AE on synthetic32 tokens; this does not establish1200-token GPU equality",
    }
