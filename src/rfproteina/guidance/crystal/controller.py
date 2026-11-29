"""Opt-in, per-model clean-state optimization for a periodic crystal target.

This module is independent of the ordinary post-integration GuidanceModel.
Coordinates used for physical losses are supplied by CrystalObjective from one
decoded ASU. The other latent tokens remain decoder context, not exact atom copies.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rfproteina.guidance.crystal.geometry import CrystalSpec

import torch
from torch import Tensor

_PRECISION_LOCK = threading.RLock()
_ATOMS = (0, 1, 2, 4, 3)  # Public atom37: N, CA, C, O, CB.


@dataclass(frozen=True)
class JointCrystalOptions:
    active_steps: tuple[int, ...] | None = None
    every_steps: int = 5
    start_t: float = 0.2
    end_t: float = 0.9
    ca_step_size: float = 0.002
    latent_step_size: float = 0.02
    max_ca_shift_A: float = 0.05  # noqa: N815 - A explicitly denotes Angstrom units.
    max_latent_shift: float = 0.02
    max_atom_shift_A: float = 0.5  # noqa: N815 - A explicitly denotes Angstrom units.
    max_bond_change_A: float = 0.05  # noqa: N815 - A explicitly denotes Angstrom units.
    backtracks: int = 8
    ca_projection: str = "master"
    final_refinement_steps: int = 0
    final_refinement_factor: float = 1.0
    geometry_quality_guard: str = "off"
    geometry_guard_tolerance: float = 1e-5
    final_decode_precision: str = "native"
    gradient_balance: str = "off"
    gradient_balance_rms_floor: float = 1.0

    def __post_init__(self):
        if self.gradient_balance not in ("off", "terminal", "all"):
            raise ValueError("gradient_balance must be 'off', 'terminal', or 'all'")
        if (
            isinstance(self.gradient_balance_rms_floor, bool)
            or not isinstance(self.gradient_balance_rms_floor, Real)
            or not math.isfinite(self.gradient_balance_rms_floor)
            or self.gradient_balance_rms_floor <= 0
        ):
            raise ValueError("gradient_balance_rms_floor must be finite and positive")
        if self.final_decode_precision not in ("native", "guidance"):
            raise ValueError("final_decode_precision must be 'native' or 'guidance'")
        if self.geometry_quality_guard not in ("off", "terminal", "all"):
            raise ValueError("geometry_quality_guard must be 'off', 'terminal', or 'all'")
        if (
            isinstance(self.geometry_guard_tolerance, bool)
            or not math.isfinite(self.geometry_guard_tolerance)
            or not 0 <= self.geometry_guard_tolerance <= 1e-4
        ):
            raise ValueError("geometry_guard_tolerance must be a finite normalized tolerance in [0, 1e-4]")
        if not isinstance(self.ca_projection, str) or self.ca_projection not in ("master", "consensus"):
            raise ValueError("ca_projection must be 'master' or 'consensus'")
        if self.active_steps is not None:
            steps = tuple(self.active_steps)
            if not steps or any(type(s) is not int or s < 0 for s in steps) or len(set(steps)) != len(steps):
                raise ValueError("active_steps must contain unique nonnegative integer indices")
            object.__setattr__(self, "active_steps", steps)
        if type(self.every_steps) is not int or self.every_steps < 1:
            raise ValueError("every_steps must be a positive integer")
        if type(self.backtracks) is not int or not 0 <= self.backtracks <= 20:
            raise ValueError("backtracks must be an integer in [0, 20]")
        if type(self.final_refinement_steps) is not int or not 0 <= self.final_refinement_steps <= 128:
            raise ValueError("final_refinement_steps must be an integer in [0, 128]")
        if isinstance(self.final_refinement_factor, bool):
            raise ValueError("final_refinement_factor must be finite and positive")
        if not 0 <= self.start_t < self.end_t < 1:
            raise ValueError("Require 0 <= start_t < end_t < 1")
        for name in (
            "ca_step_size",
            "latent_step_size",
            "max_ca_shift_A",
            "max_latent_shift",
            "max_atom_shift_A",
            "max_bond_change_A",
            "final_refinement_factor",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any] | None) -> JointCrystalOptions:
        values = dict(values or {})
        if values.get("active_steps") is not None and any(k in values for k in ("every_steps", "start_t", "end_t")):
            raise ValueError("Choose active_steps OR every_steps/start_t/end_t")
        return cls(**values)

    def multiplier(self, step: int, time: float) -> float:
        if not math.isfinite(time) or not 0 <= time < 1:
            raise ValueError("Clean-state updates require a finite time in [0, 1)")
        if self.active_steps is not None:
            return 1.0 if step in self.active_steps else 0.0
        if step % self.every_steps or not self.start_t < time < self.end_t:
            return 0.0
        return math.sin(math.pi * (time - self.start_t) / (self.end_t - self.start_t))


def _ordinary_copy(value: Any) -> Any:
    """All tensors become independent ordinary tensors before autograd."""
    if isinstance(value, Tensor):
        return value.detach().clone()
    if isinstance(value, Mapping) or hasattr(value, "keys"):
        # Native Batch exposes keys()/__getitem__ but is not iterable: Python's
        # sequence fallback would call batch[0], which only accepts string keys.
        return {key: _ordinary_copy(value[key]) for key in value.keys()}  # noqa: SIM118 - Batch is not iterable.
    if isinstance(value, list):
        return [_ordinary_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_ordinary_copy(v) for v in value)
    return value


def _balanced_component_gradients(
    parts: Mapping[str, Tensor],
    weights: Mapping[str, float],
    master: Tensor,
    latent: Tensor,
    cfg: JointCrystalOptions,
) -> tuple[Tensor, Tensor, dict[str, Any], Tensor, Tensor]:
    """Attenuate dominant terms in units of the configured motion budgets.

    Each term is differentiated through the same decoder tape. Its centered
    CA gradient and full latent gradient share one scale, preserving their
    within-term relative direction. The scale floor/sqrt(floor**2+rms**2)
    is at most one: a nearly satisfied term is never amplified. The sum is a
    proposal direction only; the original scalar and all guards still decide
    acceptance. One VJP per nonzero weighted term; no extra decoder forward.
    """
    gc, gz = torch.zeros_like(master), torch.zeros_like(latent)
    raw_gc, raw_gz = torch.zeros_like(master), torch.zeros_like(latent)
    terms = [(name, value) for name, value in parts.items() if weights[name] != 0 and value.requires_grad]
    records = {}
    for i, (name, value) in enumerate(terms):
        ca, z = torch.autograd.grad(value, (master, latent), allow_unused=True, retain_graph=i + 1 < len(terms))
        ca = torch.zeros_like(master) if ca is None else ca
        z = torch.zeros_like(latent) if z is None else z
        if not bool(torch.isfinite(ca).all() and torch.isfinite(z).all()):
            raise FloatingPointError("Nonfinite component gradient: " + name)
        ca = ca - ca.mean(0, keepdim=True)
        # Normalize dimensions before comparing CA (nm) and latent coordinates.
        ca_budget = ca * (cfg.ca_step_size / (cfg.max_ca_shift_A / 10))
        z_budget = z * (cfg.latent_step_size / cfg.max_latent_shift)
        rms = (ca_budget.square().mean() + z_budget.square().mean()).sqrt()
        floor = cfg.gradient_balance_rms_floor
        attenuation = floor / (rms.square() + floor**2).sqrt()
        raw_gc = raw_gc + weights[name] * ca
        raw_gz = raw_gz + weights[name] * z
        gc = gc + weights[name] * attenuation * ca
        gz = gz + weights[name] * attenuation * z
        records[name] = {
            "weight": float(weights[name]),
            "budget_rms": float(rms),
            "attenuation": float(attenuation),
            "ca_norm": float(ca.norm()),
            "latent_norm": float(z.norm()),
        }
    return gc, gz, {"mode": "component_soft_rms_attenuation", "vjp_calls": len(terms), "terms": records}, raw_gc, raw_gz


def _settings() -> dict[str, Any]:
    return {
        "matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "sdp": {
            name: getattr(torch.backends.cuda, name + "_sdp_enabled")()
            for name in ("math", "flash", "mem_efficient", "cudnn")
        },
        "autocast": {
            device: {
                "enabled": torch.is_autocast_enabled(device),
                "dtype": str(torch.get_autocast_dtype(device)),
                "cache_enabled": torch.is_autocast_cache_enabled(),
            }
            for device in ("cpu", "cuda")
        },
    }


def _module_state(model: torch.nn.Module) -> tuple:
    def signature(tensor: Tensor) -> tuple:
        try:
            version = tensor._version
        except RuntimeError:
            version = None
        return (
            id(tensor),
            tensor.data_ptr(),
            str(tensor.dtype),
            tuple(tensor.shape),
            str(tensor.device),
            tensor.requires_grad,
            version,
        )

    return (
        [(name, m.training) for name, m in model.named_modules()],
        [(name, signature(p)) for name, p in model.named_parameters()],
        [(name, signature(b)) for name, b in model.named_buffers()],
    )


@contextlib.contextmanager
def proposal_precision(model: torch.nn.Module) -> Iterator[dict[str, Any]]:
    """Use existing FP32 AE weights; restore caller settings even on exceptions."""
    with _PRECISION_LOCK:
        ae = getattr(model, "autoencoder", None)
        if not isinstance(model, torch.nn.Module) or not isinstance(ae, torch.nn.Module):
            raise TypeError("A real model with an autoencoder module is required")
        floating = [p for p in ae.parameters() if p.is_floating_point()]
        if not floating or any(p.dtype != torch.float32 for p in floating):
            raise ValueError("AE parameters must already be FP32; implicit model conversion is forbidden")
        if any(m.training for m in ae.modules()):
            raise ValueError("AE must be in evaluation mode")
        before = _settings()
        original = _module_state(model)
        receipt = {
            "mode": "fp32_highest_math_sdpa",
            "before": before,
            "settings_restored": False,
            "model_cast_performed": False,
        }
        try:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            for name in before["sdp"]:
                getattr(torch.backends.cuda, "enable_" + name + "_sdp")(name == "math")
            with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
                receipt["inside"] = _settings()
                yield receipt
        finally:
            for name, enabled in before["sdp"].items():
                getattr(torch.backends.cuda, "enable_" + name + "_sdp")(enabled)
            torch.backends.cudnn.allow_tf32 = before["cudnn_tf32"]
            torch.backends.cuda.matmul.allow_tf32 = before["matmul_tf32"]
            torch.set_float32_matmul_precision(before["matmul_precision"])
            receipt["after"] = _settings()
            receipt["settings_restored"] = receipt["after"] == before
            receipt["model_metadata_unchanged"] = _module_state(model) == original
            if not receipt["settings_restored"] or not receipt["model_metadata_unchanged"]:
                raise RuntimeError("Proposal changed model metadata or failed to restore precision settings")


def _capture_rng(device: torch.device) -> tuple[Tensor, int | None, Tensor | None]:
    index = (
        device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else None)
    )
    return (torch.get_rng_state(), index, torch.cuda.get_rng_state(index) if index is not None else None)


@contextlib.contextmanager
def _matched_rng(saved: tuple[Tensor, int | None, Tensor | None]) -> Iterator[None]:
    cpu, index, cuda = saved
    with torch.random.fork_rng(devices=[] if index is None else [index]):
        torch.set_rng_state(cpu)
        if index is not None:
            torch.cuda.set_rng_state(cuda, index)
        yield


def _guard_view(
    decoded: Mapping[str, Tensor], length: int, frames: int, gly_index: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    coords = decoded["atom37_coords"]
    mask = decoded["atom_mask"]
    kinds = decoded["residue_type"]
    padding = decoded["padding_mask"]
    tokens = length * frames
    if coords.shape != (1, tokens, 37, 3) or mask.shape != coords.shape[:-1]:
        raise ValueError("Decoder atom37 coordinates/mask have incorrect shape")
    if kinds.shape != (1, tokens) or padding.shape != (1, tokens) or not bool(padding.all()):
        raise ValueError("Decoder residue types/padding do not match the registered token count")
    if mask.dtype != torch.bool or padding.dtype != torch.bool:
        raise ValueError("Decoder masks must be boolean")
    scoped = mask[..., list(_ATOMS)].clone()
    scoped[..., -1] &= kinds != gly_index
    if not bool(scoped[..., :4].all()) or not bool((scoped[..., -1] | (kinds == gly_index)).all()):
        raise ValueError("Missing an actual backbone atom or non-GLY CB")
    actual = coords[..., list(_ATOMS), :][scoped]
    if not bool(torch.isfinite(actual).all()):
        raise FloatingPointError("Nonfinite actual decoded coordinates")
    by_chain = coords.reshape(frames, length, 37, 3)
    bonds = [
        torch.linalg.vector_norm(by_chain[:, :, a] - by_chain[:, :, b], dim=-1).reshape(-1)
        for a, b in ((0, 1), (1, 2), (2, 4))
    ]
    bonds.append(torch.linalg.vector_norm(by_chain[:, :-1, 2] - by_chain[:, 1:, 0], dim=-1).reshape(-1))
    return actual, torch.cat(bonds), scoped, kinds


class JointCrystalController:
    """Own one run's clean-state controller; never patch a model class or function."""

    def __init__(
        self,
        spec: CrystalSpec,
        objective: Callable,
        decode_fn: Callable,
        model: torch.nn.Module,
        options: JointCrystalOptions | None = None,
        log_path: str | Path | None = None,
        *,
        terminal_objective: Callable | None = None,
    ):
        from rfproteina.encoding import UNIFIED_ATOM37_ENCODING

        self.spec, self.objective, self.decode_fn, self.model = spec, objective, decode_fn, model
        self.terminal_objective = terminal_objective
        self.options = options or JointCrystalOptions()
        self.gly_index = int(UNIFIED_ATOM37_ENCODING.token_to_idx["GLY"])
        if getattr(spec, "gly_index", self.gly_index) != self.gly_index:
            raise ValueError("Crystal specification GLY index differs from the public encoding")
        self.counters = {
            "prepared_batches": 0,
            "steps": 0,
            "active_steps": 0,
            "accepted_updates": 0,
            "nonzero_updates": 0,
            "decoder_calls": 0,
            "final_refinement_steps": 0,
            "final_refinement_accepted_updates": 0,
            "final_refinement_nonzero_updates": 0,
            "final_refinement_decoder_calls": 0,
        }
        self._final_update_seen = False
        self._final_sequence_logits = None
        self.last_record = None
        self.log_path = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("x") as stream:
                stream.write(
                    json.dumps(
                        {
                            "event": "configuration",
                            "options": asdict(self.options),
                            "token_count": spec.token_count,
                            "geometry_scope": "exact copies of decoded master ASU; other latents remain context",
                            "rng_policy": "matched AE evaluations; no AE RNG advance in the sampling stream",
                        }
                    )
                    + "\n"
                )

    def _record(self, record: dict[str, Any]) -> None:
        record.setdefault("ca_projection", self.options.ca_projection)
        record.setdefault("batch_index", self.counters["prepared_batches"])
        record.setdefault("counters", dict(self.counters))
        self.last_record = record
        if self.log_path is not None:
            with self.log_path.open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")

    def prepare(self, batch: Any) -> None:
        from atomworks.ml.conditions import C_SEQ

        from rfproteina.conditions import C_CRDGRP
        from rfproteina.datapipes.schema.proteina import TokenType
        from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
        from rfproteina.model_masks import compute_flow_emit_masks

        # A controller can serve multiple batches. Never reuse a prior sample's
        # terminal decoder conditions, even if this batch later fails validation.
        self._final_update_seen = False
        self._final_sequence_logits = None
        n, length, frames = self.spec.token_count, self.spec.chain_length, self.spec.frame_count
        p = batch["padding_mask"]
        if p.dtype != torch.bool or p.shape != (1, n) or not bool(p.all()):
            raise ValueError("joint_crystal requires batch1 with exactly the registered real tokens and no padding")
        if batch["token_type"].shape != p.shape or not bool((batch["token_type"] == TokenType.PROTEIN).all()):
            raise ValueError("joint_crystal supports non-atomized protein tokens only")
        if not all(bool(mask.all()) for mask in compute_flow_emit_masks(batch).values()):
            raise ValueError("joint_crystal does not support context/fixed/non-latent tokens")
        if batch[C_SEQ.full_name].shape != p.shape or not bool(
            (batch[C_SEQ.full_name] == UNIFIED_ATOM37_ENCODING.token_to_idx["<M>"]).all()
        ):
            raise ValueError("joint_crystal requires unspecified sequence for every token")
        if bool((batch[C_CRDGRP.full_name] >= 0).any()) or bool(
            batch.get("coord_cond_mask", torch.zeros_like(p)).any()
        ):
            raise ValueError("joint_crystal does not support fixed coordinate groups")
        chains = batch["chain_iid"]
        if chains.shape != p.shape:
            raise ValueError("Missing token chain identity")
        chunks = chains.reshape(frames, length)
        if not bool((chunks == chunks[:, :1]).all()) or len(torch.unique(chunks[:, 0])) != frames:
            raise ValueError("Tokens must be ordered as distinct equal-length chain blocks matching spec.frames")
        self.counters["prepared_batches"] += 1
        self._record(
            {
                "event": "validated_batch",
                "token_count": n,
                "chain_length": length,
                "frame_count": frames,
                "padding_tokens": 0,
            }
        )

    def initialize(self, state: Mapping[str, Tensor], batch: Any) -> dict[str, Tensor]:
        # Tie the existing random CA draws, without adding full-scale target translations at t=0.
        master = state["bb_ca"][0, : self.spec.chain_length]
        linear = self.spec.tie_ca(master) - self.spec.tie_ca(torch.zeros_like(master))
        return {**state, "bb_ca": linear.to(state["bb_ca"].dtype)}

    def _clean_master_ca(self, ca_nm: Tensor) -> Tensor:
        if self.options.ca_projection == "consensus":
            return self.spec.consensus_master_ca(ca_nm)
        return ca_nm[0, : self.spec.chain_length]

    def finalize(self, state: Mapping[str, Tensor], batch: Any) -> dict[str, Tensor]:
        # Preserve the original output projection before any opt-in refinement.
        current = {
            **state,
            "bb_ca": self.spec.tie_ca(self._clean_master_ca(state["bb_ca"])).to(state["bb_ca"].dtype),
        }
        if self.options.final_refinement_steps:
            if not self._final_update_seen:
                raise RuntimeError("Terminal refinement requires the final sampling update's decoder conditions")
            terminal_initial = current
            for iteration in range(self.options.final_refinement_steps):
                calls_before = self.counters["decoder_calls"]
                with proposal_precision(self.model) as precision, torch.inference_mode(False), torch.enable_grad():
                    overrides, record = self._propose(
                        current,
                        batch,
                        self._final_sequence_logits,
                        self.options.final_refinement_factor,
                        terminal=True,
                    )
                # A rejected package must not even replace coordinates with a
                # numerically reprojected baseline. No flow integration follows.
                changed = bool(
                    record["accepted"]
                    and record["max_ca_shift_A"] + record["max_latent_shift"] > 0
                    and any(not torch.equal(value, current[name]) for name, value in overrides.items())
                )
                if changed:
                    current = {**current, **overrides}
                calls = self.counters["decoder_calls"] - calls_before
                self.counters["final_refinement_steps"] += 1
                self.counters["final_refinement_accepted_updates"] += int(record["accepted"])
                self.counters["final_refinement_nonzero_updates"] += int(changed)
                self.counters["final_refinement_decoder_calls"] += calls
                stop = "rejected" if not record["accepted"] else (None if changed else "no_progress")
                record.update(
                    event="final_refinement",
                    iteration=iteration,
                    factor=self.options.final_refinement_factor,
                    precision=precision,
                    changed=changed,
                    decoder_calls=calls,
                    stop_reason=stop,
                )
                self._record(record)
                if stop is not None:
                    break
        # This is still a latent state. Independent final decode/crystal QC is
        # required; native non-CA atoms are not made exact symmetry copies here.
        final_record = {"event": "finalization", "atomic_copies_are_exact": False}
        if self.options.final_refinement_steps:
            ca_delta = (current["bb_ca"].float() - terminal_initial["bb_ca"].float()) * 10
            z_delta = current["local_latents"].float() - terminal_initial["local_latents"].float()
            final_record["terminal_net_displacement"] = {
                "reference": "initial integrated state after original CA projection",
                "all_frame_ca_max_A": float(torch.linalg.vector_norm(ca_delta, dim=-1).max()),
                "all_frame_ca_rms_A": float(ca_delta.square().sum(-1).mean().sqrt()),
                "master_latent_max": float(
                    torch.linalg.vector_norm(z_delta[0, : self.spec.chain_length], dim=-1).max()
                ),
                "all_frame_latent_max": float(torch.linalg.vector_norm(z_delta, dim=-1).max()),
            }
        self._record(final_record)
        return current

    def format_final_sample(self, state: Mapping[str, Tensor], batch: Any) -> dict[str, Tensor]:
        """Decode the exported sample with the optimizer's precision policy.

        The native/default path does not call this method. No model weights,
        coordinates, sequence conditions, or random draws are reused from a
        proposal: this formats the actual final state supplied by the sampler.
        The surrounding inference/no-grad mode is retained; no gradient tape
        or extra optimization step is created.
        """
        if self.options.final_decode_precision != "guidance":
            raise ValueError("format_final_sample requires final_decode_precision='guidance'")
        if any(state[name].dtype != torch.float32 for name in ("bb_ca", "local_latents")):
            raise ValueError(
                "Guidance-precision export requires FP32 final CA/latent states; implicit casting is forbidden"
            )
        with proposal_precision(self.model) as precision, torch.no_grad():
            result = self.model.sample_formatting(
                x=state,
                ret_mode="coors37_n_aatype",
                batch=batch,
            )
        self._record(
            {
                "event": "final_decode",
                "precision_policy": "guidance",
                "precision": precision,
                "state_dtypes": {key: str(value.dtype) for key, value in state.items() if isinstance(value, Tensor)},
                "coordinate_dtype": str(result["coors"].dtype),
                "decoder_calls": 1,
                "native_context_chains_are_exact_copies": False,
            }
        )
        return result

    def update(
        self,
        clean: Mapping[str, Tensor],
        state: Mapping[str, Tensor],
        batch: Any,
        t: Mapping[str, Tensor],
        step: int,
        nsteps: int,
        sequence_logits: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if self.counters["prepared_batches"] == 0:
            raise RuntimeError("prepare must validate the real batch before sampling")
        if self.options.active_steps is not None and max(self.options.active_steps) >= nsteps:
            raise ValueError("An active_steps index lies outside this trajectory")
        times = {}
        for name in ("bb_ca", "local_latents"):
            value = torch.as_tensor(t[name]).detach()
            if value.numel() != 1 or not bool(torch.isfinite(value).all()) or not 0 <= float(value) < 1:
                raise ValueError("Expected one finite per-modality time in [0,1)")
            times[name] = float(value)
        if self.options.final_refinement_steps and step == nsteps - 1:
            # Cache only the final update, including None for native decoders
            # without a sequence readout. This is exactly the logits object the
            # sampler returns for final formatting, captured without mutation.
            self._final_sequence_logits = None if sequence_logits is None else sequence_logits.detach().clone()
            self._final_update_seen = True
        self.counters["steps"] += 1
        factor = self.options.multiplier(step, times["bb_ca"])
        if factor == 0:
            projected = self.spec.tie_ca(self._clean_master_ca(clean["bb_ca"])).to(clean["bb_ca"].dtype)
            self._record({"event": "step", "step": step, "t": times, "active": False})
            return {"bb_ca": projected}
        with proposal_precision(self.model) as precision, torch.inference_mode(False), torch.enable_grad():
            overrides, record = self._propose(clean, batch, sequence_logits, factor)
        record.update(event="step", step=step, t=times, active=True, multiplier=factor, precision=precision)
        self.counters["active_steps"] += 1
        self.counters["accepted_updates"] += int(record["accepted"])
        self.counters["nonzero_updates"] += int(
            record["accepted"] and record["max_ca_shift_A"] + record["max_latent_shift"] > 0
        )
        self._record(record)
        return overrides

    def _propose(
        self, clean: Mapping[str, Tensor], batch: Any, logits: Tensor | None, factor: float, *, terminal: bool = False
    ) -> tuple[dict[str, Tensor], dict[str, Any]]:
        cfg = self.options
        objective = self.terminal_objective if terminal and self.terminal_objective is not None else self.objective
        balance = cfg.gradient_balance == "all" or (terminal and cfg.gradient_balance == "terminal")
        if balance and (
            not callable(getattr(objective, "component_losses", None)) or not hasattr(objective, "weights")
        ):
            raise TypeError("gradient_balance requires an objective with component_losses and weights")
        component_parts = {}
        guard_geometry = cfg.geometry_quality_guard == "all" or (terminal and cfg.geometry_quality_guard == "terminal")
        # Optional measurements never enter the disabled numerical/RNG path.
        if guard_geometry:
            from .chemistry import compare_geometry, measure_master_geometry

        measured = []
        ordinary = _ordinary_copy({"clean": clean, "batch": batch, "sequence_logits": logits})
        source = ordinary["clean"]
        master = self._clean_master_ca(source["bb_ca"]).float().requires_grad_(True)
        latent = source["local_latents"].float().requires_grad_(True)
        saved_rng = _capture_rng(master.device)

        def evaluate(
            ca: Tensor, z: Tensor
        ) -> tuple[dict[str, Tensor], tuple[Tensor, Tensor, Tensor, Tensor], Tensor, dict[str, float]]:
            state = {"bb_ca": self.spec.tie_ca(ca), "local_latents": z}
            with _matched_rng(saved_rng):
                decoded = self.decode_fn(
                    state, {"batch": ordinary["batch"], "sequence_logits": ordinary["sequence_logits"]}
                )
            self.counters["decoder_calls"] += 1
            view = _guard_view(decoded, self.spec.chain_length, self.spec.frame_count, self.gly_index)
            if guard_geometry:
                with torch.no_grad():
                    measured[:] = [
                        measure_master_geometry(decoded, chain_length=self.spec.chain_length, gly_index=self.gly_index)
                    ]
            if balance and torch.is_grad_enabled():
                loss, diagnostics, parts = objective.component_losses(state, decoded)
                component_parts.update(parts)
            else:
                loss, diagnostics = objective(state, decoded)
            if loss.ndim != 0 or not bool(torch.isfinite(loss)):
                raise FloatingPointError("Joint objective must return a finite scalar")
            diagnostics = {str(k): float(v) for k, v in diagnostics.items()}
            if not all(math.isfinite(v) for v in diagnostics.values()):
                raise FloatingPointError("Nonfinite objective diagnostics")
            return state, view, loss, diagnostics

        initial, base, energy, before = evaluate(master, latent)
        baseline_geometry = measured[0] if guard_geometry else None
        balance_record = None
        if balance:
            gc, gz, balance_record, raw_gc, raw_gz = _balanced_component_gradients(
                component_parts, objective.weights, master, latent, cfg
            )
            component_parts.clear()
        else:
            gc, gz = torch.autograd.grad(energy, (master, latent), allow_unused=True)
        gc = torch.zeros_like(master) if gc is None else gc
        gz = torch.zeros_like(latent) if gz is None else gz
        if not bool(torch.isfinite(gc).all() and torch.isfinite(gz).all()):
            raise FloatingPointError("Nonfinite joint gradient")
        gc = gc - gc.mean(0, keepdim=True)

        def limited(direction: Tensor, cap: float) -> Tensor:
            size = torch.linalg.vector_norm(direction, dim=-1).max()
            return direction * (cap / size.clamp_min(cap)).clamp(max=1)

        dc = limited(-cfg.ca_step_size * factor * gc, cfg.max_ca_shift_A / 10)
        dz = limited(-cfg.latent_step_size * factor * gz, cfg.max_latent_shift)
        if balance_record is not None:
            balance_record["original_loss_directional_derivative_after_caps"] = float(
                (raw_gc * dc).sum() + (raw_gz * dz).sum()
            )
        baseline_energy = float(energy.detach())
        base = tuple(x.detach().clone() for x in base)
        accepted, attempts = False, []
        chosen = {"bb_ca": initial["bb_ca"].detach().to(clean["bb_ca"].dtype)}
        after = before
        chosen_ca_shift = chosen_z_shift = 0.0
        # alpha=0 checks precision/context/mask stability before trusting a line search.
        with torch.no_grad():
            _, zero, zero_energy, _ = evaluate(master, latent)
            same_zero = torch.equal(base[2], zero[2]) and torch.equal(base[3], zero[3])
            zero_motion = float((base[0] - zero[0]).abs().max()) if same_zero else math.inf
            if (
                not same_zero
                or zero_motion > 1e-5
                or abs(float(zero_energy) - baseline_energy) > 1e-5 * max(1, abs(baseline_energy))
            ):
                raise RuntimeError("Matched alpha-zero decode is inconsistent with the gradient baseline")
            for attempt in range(cfg.backtracks + 1):
                alpha = 2.0**-attempt
                candidate, view, trial_energy, details = evaluate(master + alpha * dc, latent + alpha * dz)
                same = torch.equal(base[2], view[2]) and torch.equal(base[3], view[3])
                atom_shift = float(torch.linalg.vector_norm(view[0] - base[0], dim=-1).max()) if same else math.inf
                bond_change = float((view[1] - base[1]).abs().max()) if same else math.inf
                bond_frame = None
                if same:
                    # _guard_view concatenates three [F,L] intrachain bond
                    # families, followed by [F,L-1] peptide bonds.
                    index = int((view[1] - base[1]).abs().argmax())
                    block = self.spec.frame_count * self.spec.chain_length
                    bond_frame = (
                        (index % block) // self.spec.chain_length
                        if index < 3 * block
                        else (index - 3 * block) // (self.spec.chain_length - 1)
                    )
                guards = {
                    "same_actual_mask_and_type": same,
                    "nonincreasing_joint_objective": float(trial_energy) <= baseline_energy + 1e-7,
                    "atom_motion": atom_shift <= cfg.max_atom_shift_A,
                    "bond_change": bond_change <= cfg.max_bond_change_A,
                }
                geometry_details = None
                if guard_geometry:
                    # Masks/types must agree before comparing stable residue IDs.
                    guards["master_geometry_nonworsening"] = False
                    if same:
                        comparison = compare_geometry(
                            baseline_geometry, measured[0], normalized_tolerance=cfg.geometry_guard_tolerance
                        )
                        guards["master_geometry_nonworsening"] = comparison.passed
                        geometry_details = {}
                        for name, old in baseline_geometry.families.items():
                            new = measured[0].families[name]
                            delta = (new.violation - old.violation) / old.scale
                            bad = ~comparison.nonworsening[name]
                            # Each identity remains independent; these summaries
                            # explain a decision, but never replace the itemwise guard.
                            ids = torch.nonzero(bad, as_tuple=False).flatten()
                            worst = ids[delta[ids].argsort(descending=True)[:5]]
                            geometry_details[name] = {
                                "unit": old.unit,
                                "scale": old.scale,
                                "lower": old.lower,
                                "upper": old.upper,
                                "failed_items": int(bad.sum()),
                                "old_degenerate": int(old.degenerate.sum()),
                                "new_degenerate": int(new.degenerate.sum()),
                                "max_normalized_increase": float(delta.max()) if delta.numel() else 0.0,
                                "worst_failed_items": [
                                    {
                                        "residue_index": int(old.residue_index[i]),
                                        "next_residue_involved": old.next_residue_involved,
                                        "old_value": float(old.values[i]),
                                        "new_value": float(new.values[i]),
                                        "old_violation": float(old.violation[i]),
                                        "new_violation": float(new.violation[i]),
                                    }
                                    for i in worst
                                ],
                            }
                attempts.append(
                    {
                        "alpha": alpha,
                        "loss": float(trial_energy),
                        "components": details,
                        "guards": guards,
                        "max_atom_shift_A": atom_shift if same else None,
                        "max_bond_change_A": bond_change if same else None,
                        "max_bond_change_frame": bond_frame,
                    }
                )
                if guard_geometry:
                    attempts[-1]["master_geometry_comparison"] = geometry_details
                if all(guards.values()):
                    accepted = True
                    chosen = {name: value.detach().to(clean[name].dtype) for name, value in candidate.items()}
                    chosen_ca_shift = float(torch.linalg.vector_norm(alpha * dc, dim=-1).max()) * 10
                    chosen_z_shift = float(torch.linalg.vector_norm(alpha * dz, dim=-1).max())
                    after = details
                    break
        record = {
            "objective_phase": "terminal" if terminal else "sampling",
            "accepted": accepted,
            "before": before,
            "after": after,
            "baseline_loss": baseline_energy,
            "alpha_zero_max_coordinate_error_A": zero_motion,
            "gradient_ca_norm": float(gc.norm()),
            "gradient_latent_norm": float(gz.norm()),
            "max_ca_shift_A": chosen_ca_shift,
            "max_latent_shift": chosen_z_shift,
            "trials": attempts,
            "rng_policy": "matched decode draws, outer RNG unchanged",
        }
        if balance_record is not None:
            record["gradient_balance"] = balance_record
        return chosen, record


def validate_sampling_mode(
    *, backend: str, batch_size: int, search: Any, guidance: Any, args: Mapping[str, Any]
) -> None:
    """Reject unsupported modes before constructing an optimizer or opening logs."""
    partial = any(
        args.get(k) is not None for k in ("partial_trajectory_fraction_steps", "partial_t_backbone", "partial_t_latent")
    )
    if (
        backend != "native"
        or search is not None
        or guidance is not None
        or batch_size != 1
        or partial
        or args.get("inverse_folding", False)
        or args.get("couple_partial_t", False)
        or float(args.get("guidance_w", 1.0)) != 1.0
    ):
        raise ValueError(
            "joint_crystal supports native full vanilla batch1 generation without other guidance or fixed/partial tasks"
        )


def build_controller(config: Mapping[str, Any], model: Any, output_directory: str | Path) -> JointCrystalController:
    """Build only after opt-in; load external data rather than repository-local assets."""
    from rfproteina.guidance.crystal.geometry import CrystalSpec
    from rfproteina.guidance.crystal.objective import CrystalObjective, DensityField

    values = dict(config)
    unknown = set(values) - {
        "spec_file",
        "density_file",
        "weights",
        "terminal_weights",
        "options",
        "objective_options",
        "terminal_objective_options",
    }
    if unknown:
        raise ValueError(f"Unknown joint_crystal configuration keys: {sorted(unknown)}")
    spec_path = Path(values["spec_file"]).expanduser().resolve(strict=True)
    spec = CrystalSpec.from_dict(json.loads(spec_path.read_text()))
    density_path = (
        Path(values["density_file"]).expanduser().resolve(strict=True) if values.get("density_file") else None
    )
    density = DensityField.from_npz(density_path) if density_path else None
    objective = CrystalObjective(
        spec,
        density=density,
        weights=dict(values.get("weights") or {}),
        **dict(values.get("objective_options") or {}),
    )
    overrides = values.get("terminal_weights")
    option_overrides = values.get("terminal_objective_options")
    objective_options = {
        "tail_topk": objective.tail_topk,
        "intrachain_tail_topk": objective.intrachain_tail_topk,
        "geometry_repair_pooling": objective.geometry_repair_pooling,
        "periodic_repulsion_margin_A": objective.periodic_repulsion_margin_A,
    }
    terminal_objective = None
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise TypeError("terminal_weights must be a weight mapping or null")
        if set(overrides) - set(objective.weights):
            raise ValueError("Unknown terminal objective weight")
        if any(
            isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w) or w < 0 for w in overrides.values()
        ):
            raise ValueError("Terminal weights must be finite nonnegative numbers, excluding booleans")
    if option_overrides is not None:
        if not isinstance(option_overrides, Mapping):
            raise TypeError("terminal_objective_options must be an option mapping or null")
        if set(option_overrides) - set(objective_options):
            raise ValueError("Unknown terminal objective option")
    if overrides is not None or option_overrides is not None:
        terminal_objective = CrystalObjective(
            spec,
            density=density,
            weights={**objective.weights, **(overrides or {})},
            **{**objective_options, **(option_overrides or {})},
        )
    controller = JointCrystalController(
        spec,
        objective,
        model.decode_for_guidance,
        model,
        options=JointCrystalOptions.from_dict(values.get("options")),
        log_path=Path(output_directory) / "joint_crystal.jsonl",
        terminal_objective=terminal_objective,
    )
    controller._record(
        {
            "event": "sources",
            "spec_file": str(spec_path),
            "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
            "density_file": str(density_path) if density_path else None,
            "density_sha256": hashlib.sha256(density_path.read_bytes()).hexdigest() if density_path else None,
            "weights": dict(values.get("weights") or {}),
            "terminal_weight_overrides": None if overrides is None else dict(overrides),
            "terminal_objective_reuses_sampling": terminal_objective is None,
            "effective_sampling_weights": dict(objective.weights),
            "effective_terminal_weights": dict((terminal_objective or objective).weights),
            "objective_options": objective_options,
            "terminal_objective_option_overrides": None if option_overrides is None else dict(option_overrides),
            "effective_terminal_objective_options": {
                name: getattr(terminal_objective or objective, name) for name in objective_options
            },
        }
    )
    return controller
