"""Real public Batch copy/formatter regressions, without model weights or inference.

Set RFD4_CRYSTAL_INPUT_CIF to an external unconditioned six-chain, 1200-token
annotated CIF to exercise the actual inference preparation pipeline as well.
No experiment-specific input is distributed with this test.
"""

import hashlib
import os
from collections.abc import Iterator
from dataclasses import is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from atomworks.ml.conditions import C_SEQ

import rfproteina.conditions  # noqa: F401 - register annotated-CIF conditions before parsing.
from rfproteina.datapipes.collate import collate_batch
from rfproteina.datapipes.schema.base import PaddedBatchedDataSample
from rfproteina.datapipes.schema.proteina import ProteinaDataSample, TokenType
from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
from rfproteina.guidance.crystal.controller import _ordinary_copy
from rfproteina.proteina import Proteina


def tensor_leaves(value: Any, path: tuple = ()) -> Iterator[tuple[tuple, torch.Tensor]]:
    if isinstance(value, torch.Tensor):
        yield path, value
    elif hasattr(value, "keys"):
        for key in list(value.keys()):
            yield from tensor_leaves(value[key], (*path, key))
    elif isinstance(value, list | tuple):
        for index, child in enumerate(value):
            yield from tensor_leaves(child, (*path, index))


def tensor_bytes(value: torch.Tensor) -> bytes:
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def assert_copy_contract(batch: PaddedBatchedDataSample) -> dict:
    assert is_dataclass(batch) and not isinstance(batch, dict)
    source = {path: (tensor, tensor_bytes(tensor)) for path, tensor in tensor_leaves(batch)}
    assert source and all(torch.is_inference(tensor) for tensor, _ in source.values())
    rng = torch.get_rng_state().clone()
    with torch.inference_mode(False):
        copied = _ordinary_copy(batch)
    assert isinstance(copied, dict) and set(copied) == set(batch.keys())
    assert torch.equal(rng, torch.get_rng_state())
    copied_tensors = dict(tensor_leaves(copied))
    assert set(copied_tensors) == set(source)
    for path, (original, original_bytes) in source.items():
        tensor = copied_tensors[path]
        assert not torch.is_inference(tensor) and not tensor.requires_grad
        assert tensor.dtype == original.dtype and tensor.shape == original.shape
        assert tensor_bytes(tensor) == original_bytes == tensor_bytes(original)
        if original.numel():
            assert tensor.data_ptr() != original.data_ptr()
    # The real schema's convenience aliases resolve to these canonical metadata
    # keys. Native atom37 decoding uses tensor keys, not legacy *_batch aliases.
    assert copied["example_id"] == batch["example_id_batch"]
    assert copied["atom_array"] is batch["atom_array_batch"] or copied["atom_array"] == batch["atom_array_batch"]
    return copied


class SchemaDecoder(torch.nn.Module):
    """Only the AE return schema, to exercise the real public atom37 formatter."""

    def decode(self, batch: dict, required_atom_mask: torch.Tensor | None = None) -> dict:
        ca, latent = batch["ca_coors_nm"], batch["z_latent"]
        n = ca.shape[1]
        assert batch["padding_mask"].shape == (1, n)
        assert bool(batch["padding_mask"].all())
        assert required_atom_mask.shape == (1, n, 37)
        assert not bool(required_atom_mask.any())
        assert bool((batch[C_SEQ.full_name] == UNIFIED_ATOM37_ENCODING.token_to_idx["ALA"]).all())
        coords = ca[:, :, None, :] + latent[..., :1, None] * 0.01
        return {
            "coors_nm": coords.expand(-1, -1, 37, -1),
            "residue_type": batch[C_SEQ.full_name],
            "emit_mask": batch["supports_local_latent"],
            "atom_mask": torch.ones((1, n, 37), dtype=torch.bool),
        }


class NativeFormatter(torch.nn.Module):
    decode_for_guidance = Proteina.decode_for_guidance
    _format_sample_local_latents = Proteina._format_sample_local_latents

    def __init__(self) -> None:
        super().__init__()
        self.autoencoder = SchemaDecoder()
        self.inf_cfg = SimpleNamespace(args={"condition_decoder_on_sequence_prediction": True})


def assert_native_formatter_reads_copy(copied: dict) -> None:
    n = copied["padding_mask"].shape[1]
    original_sequence = tensor_bytes(copied[C_SEQ.full_name])
    ca = torch.zeros((1, n, 3), requires_grad=True)
    latent = torch.ones((1, n, 32), requires_grad=True)
    logits = torch.zeros((1, n, UNIFIED_ATOM37_ENCODING.n_tokens))
    logits[..., UNIFIED_ATOM37_ENCODING.token_to_idx["ALA"]] = 1
    decoded = NativeFormatter().decode_for_guidance(
        {"bb_ca": ca, "local_latents": latent}, {"batch": copied, "sequence_logits": logits}
    )
    assert decoded["atom37_coords"].shape == (1, n, 37, 3)
    assert bool(decoded["padding_mask"].all())
    gc, gz = torch.autograd.grad(decoded["atom37_coords"].sum(), (ca, latent))
    assert bool(torch.isfinite(gc).all() and torch.isfinite(gz).all())
    assert gc.abs().sum() > 0 and gz.abs().sum() > 0
    assert tensor_bytes(copied[C_SEQ.full_name]) == original_sequence


def test_real_schema_batch_copy_handles_key_protocol_and_runtime_tensors() -> None:
    with torch.inference_mode():
        features = {
            "token_type": torch.full((6,), TokenType.PROTEIN, dtype=torch.int16),
            "supports_local_latent": torch.ones(6, dtype=torch.bool),
            "chain_iid": torch.arange(6, dtype=torch.int16) // 3,
        }
        batch = collate_batch([{"example_id": "public-schema-copy", "feats": features}], ProteinaDataSample)
        batch["runtime_nested"] = {"state": [torch.ones(1, 6, 3)], "scalar": torch.tensor(1.0)}
    # This is the precise unsupported iteration protocol that caused the failure:
    # Python falls back to __getitem__(0), while Batch accepts string keys only.
    with pytest.raises(TypeError):
        next(iter(batch))
    copied = assert_copy_contract(batch)
    assert copied["runtime_nested"]["scalar"].ndim == 0
    assert_native_formatter_reads_copy(copied)
    copied["padding_mask"][0, 0] = False
    assert bool(batch["padding_mask"].all())


@pytest.mark.skipif(not os.environ.get("RFD4_CRYSTAL_INPUT_CIF"), reason="external actual input is opt-in")
def test_actual_1200_token_pipeline_batch_copy_and_native_formatter() -> None:
    from atomworks.io import parse
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus

    from rfproteina.datapipes.pipeline import build_design_validation_pipeline
    from rfproteina.utils.parse_presets import ANNOTATED_CIF

    path = Path(os.environ["RFD4_CRYSTAL_INPUT_CIF"])
    before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            array = as_atom_array_plus(parse(str(path), config=ANNOTATED_CIF)["assemblies"]["1"][0])
            pipeline = build_design_validation_pipeline(expandable_segment_rng=np.random.default_rng(17))
            example = pipeline({"atom_array": array, "example_id": "actual-crystal-input-copy"})
            batch = collate_batch([example], ProteinaDataSample, fixed_dimensions=None)
            batch["runtime_nested"] = {"x_t": {"local_latents": torch.zeros(1, 1200, 32)}}
        assert batch["padding_mask"].shape == (1, 1200) and bool(batch["padding_mask"].all())
        assert torch.unique(batch["chain_iid"], return_counts=True)[1].tolist() == [200] * 6
        copied = assert_copy_contract(batch)
        assert_native_formatter_reads_copy(copied)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before_hash
    finally:
        np.random.set_state(numpy_state)
