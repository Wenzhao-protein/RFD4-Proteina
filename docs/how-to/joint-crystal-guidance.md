# Experimental joint crystal guidance

This fork adds an **opt-in clean-state controller** to public RFD4-Proteina. It
optimizes Cα coordinates and decoder latents together against the same decoded
ASU and its exact crystallographic copies. It is an experimental optimizer, not
a validated crystal-design pipeline or evidence of improved design success rate.
Ordinary inference retains `generation.joint_crystal: null`.

The implementation uses public model interfaces and independent geometric code.
It does not contain the private crystal-development repository, checkpoints,
private structures, density maps, or local deployment files.

## What is synchronized

Let `c` be the master-chain Cα coordinates and `z` the full conditioning-shell
latent tensor. Every evaluation follows this path:

```text
c -> exact CA copies and one global centering -> native decoder(copies, z)
                                               |
                                               v
                           decoded master atoms, in crystal coordinates
                                               |
                                               v
                        exact affine atom copies R_i X_master + t_i
                                               |
                                               v
                   one loss: shape + periodic repulsion + contacts + chemistry
                                               |
                                               v
                  gradients to c AND z -> common backtracking -> joint accept
```

The same master atoms occur at both ends of periodic interactions. Differentiating
only the first end would give the wrong gradient. No arbitrary rotation is applied
to latent channels, and no decode/transform/re-encode cycle is needed. The
decoder still sees all tokens: six 200-residue chains are **1200 real tokens**,
not 200 tokens. Latents for the other frames remain decoder context; they are
not asserted to decode into exact atomic replicas.

At each sampling step, the clean Cα prediction is projected to the specified
frames. At selected steps, Cα and all latent tokens receive a simultaneous
proposal with separate step-size caps and one shared line-search multiplier.
The public flow matcher's own clean-to-velocity conversion is then used for both
updated modalities, including `v_guided` when present. At initialization only
the rotational part is applied to Cα noise; full crystal translations are not
inserted into the time-zero noise. Intermediate stochastic noisy states are not
claimed to be exact symmetric assemblies. The final Cα state is projected again.

## Supported scope and safeguards

- Native full vanilla sampling, batch size one, contiguous equal-length protein
  chains, canonical unspecified sequences, no fixed-coordinate/context tokens.
- Exact token count and no padding; use `compile_lengths=null` for this workflow.
  Partial diffusion, inverse folding, BioIR, search, and additional guidance are
  rejected rather than silently bypassing this controller.
- Existing AE weights must be FP32 and in evaluation mode. Proposals disable AMP,
  use highest FP32 precision and math SDPA, and restore caller settings. They do
  not cast model weights or accumulate parameter gradients.
- Gradient, zero-step control, and trial evaluations replay the same Torch RNG
  state without advancing the sampler's RNG. Inference tensors are copied into
  ordinary tensors before autograd.
- An accepted proposal must preserve actual atom masks and residue types, not
  increase the combined objective, and stay within atom-motion and bond-change
  guards across every decoded frame. Rejection keeps the projected Cα baseline
  and the original latent tensor. These are relative guards, not proof that an
  already defective input backbone is physically valid.

## Geometry and density inputs

Provide a JSON geometry file with these keys:

| Key | Meaning |
| --- | --- |
| `chain_length` | Residues per frame, at least two. |
| `cell_A` | Right-handed 3×3 cell basis; lattice vectors are **columns**, in Å. |
| `operators_fractional` | Complete unit-cell 4×4 fractional operators, including centering. |
| `frames_A` | Selected 4×4 Cartesian operators, translations in Å; identity first. |
| `anchor_A` | Fixed master Cα centroid in the crystal coordinate system, in Å. |
| `contacts_A` | Optional selected Cartesian partner operations to attract; identity prohibited. |

The operators must form a group modulo lattice translations, preserve the cell,
and have determinant +1 in Cartesian coordinates. Every selected frame and
contact must belong to that group plus an integer lattice translation. Residue
indices are derived from RFD4's checkpoint vocabulary; do not substitute a
zero-based 20-amino-acid encoding.

[The P4₂22 example](../examples/joint-crystal/p4222_schematic.json) has eight
unit-cell operators and six conditioning frames of 200 residues. It is a
**schema example**, not a docked candidate: it does not establish adequate
contacts, interlocking, a channel, or a particular solvent fraction. Replace
the cell, anchor, frames, and contacts with independently checked docking data.

An optional `.npz` density field contains:

- `sdf_A`: signed distance values, negative inside, array order **Z,Y,X**; or
  binary `occupancy` containing both empty and occupied voxels.
- `origin_A`: XYZ world coordinates of voxel `(0,0,0)`'s **center**, in Å.
- `voxel_A`: positive scalar or XYZ spacings, in Å.
- Optional `target_points_A`: nonempty K×3 target-material points in world Å.
  Otherwise up to 512 deterministic occupied voxel centers are selected.

The loader does not infer MRC origins, rescale volumes, rotate the map, or load
pickled objects. Convert such inputs explicitly and verify alignment first.
The shape loss combines soft Cα containment and target coverage; it allows
departures into solvent. It is a coarse occupancy restraint, not atomwise
electron-density fitting. It does not make protein/polyhedron volumes equal.

## Running a controlled comparison

Use a correctly annotated, completely unconditioned CIF containing exactly six
200-residue protein chains in the same order as the frames. The ordinary input
preparation documentation applies; do not invent padding or hidden extra chains.
With a matching installed public model and AE, the opt-in command is:

```bash
rfd4-generate \
  inputs=/absolute/path/six_chains_200.cif \
  out_dir=/absolute/path/new_crystal_run \
  batch_size=1 num_replicates=1 seed=17 compile_lengths=null inference_backend=native \
  '+generation.joint_crystal.spec_file=/absolute/path/crystal.json' \
  '+generation.joint_crystal.density_file=/absolute/path/density.npz' \
  '+generation.joint_crystal.options.every_steps=5' \
  '+generation.joint_crystal.options.start_t=0.2' \
  '+generation.joint_crystal.options.end_t=0.9'
```

Omit `density_file` only for an intentional no-density ablation. Alternatively,
set `options.active_steps` to a list of zero-based indices, and omit the three
cadence options above. Always use a fresh output directory. `joint_crystal.jsonl`
records source hashes, effective options, every trial, loss components, motion,
mask/type stability, acceptance/rejection, precision restoration, and counters.
For an ordinary-inference control, use the same input, seed, checkpoints, sampling
schedule and precision, with `generation.joint_crystal=null` and a different
output directory. Evaluate both with the same independent structural criteria.

### Editable experiment preset and exact trigger lists

The `inference_crystal_joint` experiment exposes the optional controller without
changing ordinary inference or the controller's original defaults:

```bash
rfd4-generate \
  inference_experiment=inference_crystal_joint \
  inputs=/absolute/path/six_chains_200.cif \
  out_dir=/absolute/path/new_crystal_run \
  generation.joint_crystal.spec_file=/absolute/path/crystal.json \
  generation.joint_crystal.density_file=/absolute/path/density.npz \
  generation.args.nsteps=60 \
  'generation.joint_crystal.options.active_steps=[10,25,40,50]'
```

The list selects **zero-based sampling iteration indices**, not modality times
or recycle passes: `[10,25,40,50]` requests the 11th, 26th, 41st and 51st
iterations. These are opportunities for a guarded joint CA/latent update;
backtracking can reject the proposal. They are not atom swapping operations.
Indices must be unique nonnegative integers below `generation.args.nsteps`.
Do not combine a non-null list with `every_steps`, `start_t` or `end_t`.

Leaving `active_steps=null` preserves the original every-5 cadence, CA-time
window `(0.2,0.9)`, and sine multiplier. Explicit list entries have multiplier
one. Consequently, comparing the default with a later list changes both timing
and proposal strength. To compare timing while holding the other settings fixed,
use two explicit lists with the same length, such as `[5,10,15,20]` versus
`[10,25,40,50]` for a 60-step trajectory. The integrator's response to a clean-state
increment also changes with time, so equal proposal counts and caps do not imply
equal changes to the noisy states. Inspect the logged steps and multipliers
instead of assuming all modalities advance at the same rate.

### Optional consensus of clean CA predictions

`generation.joint_crystal.options.ca_projection=master` is the default and
retains the original behavior: take the first chain's clean CA prediction and
replicate it. Set it to `consensus` to inverse-transform all frame predictions
into the ASU frame, average corresponding residues, recenter, and replicate
that consensus. It is a least-squares projection with the same fixed anchor,
cell and rotations; it does not change the number of real tokens.

Consensus is used for clean-state projection and finalization. Initialization
keeps the original rotated master noise without terminal affine translations.
Neither mode couples subsequently added stochastic noise. Latents are never
averaged or rotated by this option, and sequence predictions are not tied.
Atomic proposals still use one master CA variable and full-context latent
decoding. The projection itself requires no extra neural-network or AE forward;
changed backtracking decisions may still change the total decoder calls and
runtime. Averaging predictions is not evidence of improved protein geometry or
crystal packing; validate it as a separate ablation.

### Optional worst-defect terms and terminal refinement

The original mean penalties can decrease while a small number of defects get
worse. Two **disabled-by-default** weights expose an experimental alternative:
`generation.joint_crystal.weights.repulsion_tail` and
`generation.joint_crystal.weights.bond_tail`. The first averages the largest
`K` squared periodic overlap deficits among the same directed backbone/actual-CB
pairs used by ordinary repulsion. The second averages the largest `K` squared
ASU backbone bond-length violations, pooling N–CA, CA–C, C–O, and peptide C–N
bonds with the existing 0.08 Å soft tolerance. If fewer than `K` candidates
exist, all candidates are averaged; zeros remain eligible. Set `K` with
`generation.joint_crystal.objective_options.tail_topk` (positive integer,
default 16). These terms supplement the original losses and do not alter QC.
They remain soft penalties, not guarantees of non-worsening individual defects.

`generation.joint_crystal.options.final_refinement_steps` (default 0, maximum
128) requests extra joint CA/latent proposals **after the last integration**,
using the existing full-context decoder, objective and atom/bond motion guards.
This differs from adding sampling index 59 to a 60-step schedule: there is no
subsequent flow integration to overwrite an accepted terminal proposal.
`final_refinement_factor` scales its learning rates (default 1); existing motion
caps still apply. Rejection or no nonzero update stops refinement early. Each
iteration can incur multiple AE decodes and one gradient calculation; it does
not invoke another flow-model prediction. Last-step sequence-conditioning
logits are retained only when this feature is enabled. Latents are neither
rotated nor copied between frames.

For example, a controlled experimental addition to a configured run is:

```bash
generation.joint_crystal.weights.repulsion_tail=4 \
generation.joint_crystal.weights.bond_tail=20 \
generation.joint_crystal.objective_options.tail_topk=16 \
generation.joint_crystal.options.final_refinement_steps=64 \
generation.joint_crystal.options.final_refinement_factor=4
```

These are **test settings, not established recommendations**. Inspect separate
sampling and `final_refinement` records, their before/after loss components,
achieved movement, and the frame limiting the bond-change guard. Iteration
counts alone are not a measure of structural repair. A per-update CA cap of
0.05 Å may require many accepted updates to resolve an Å-scale crossing.

### Separate final-stage weights

`generation.joint_crystal.terminal_weights` defaults to `null`, which reuses the
sampling objective without changing its arithmetic or decoder calls. An optional
mapping overrides only the named weights during final refinement. All omitted
values inherit the **effective sampling weights**, including user overrides;
the density field, crystal specification, pooling and `tail_topk` stay the same.
Early sampling never uses the terminal mapping. With zero final iterations the
mapping has no numerical effect.

For example, to test local chemistry repair after the flow trajectory is fixed:

```bash
'generation.joint_crystal.terminal_weights={geometry_repair:0.25}'
```

A separate experiment can additionally set `density:0.0` in this mapping to
measure whether the density penalty obstructs final chemistry/contact repair.
That removes only the final-stage shape penalty; it does not edit the density
map or relax independent QC. It may permit substantial shape departure and is
an experimental comparison, not a guarantee of improved structures. Whole-atom
periodic collision, contact and ASU geometry checks remain necessary.

All baseline, gradient, alpha-zero and trial evaluations within a final proposal
use the same terminal objective. The controller never mutates its sampling
objective. Logs include effective weights for both phases and `objective_phase`
on proposals. Loss totals from different phases are not directly comparable.

### Matching the exported decode to proposal precision

`generation.joint_crystal.options.final_decode_precision` defaults to `native`.
The default retains the original final formatter and its caller's precision.
Set it to `guidance` to run the final atom decoder with the same FP32, highest
matmul precision, and math-SDPA policy used to evaluate joint proposals. The
flow trajectory, final CA/latent state, sequence logits, and crystal transforms
are unchanged. This only changes how that final state is decoded for export.
No gradient tape or re-encoding is introduced, and caller precision settings
are restored even if decoding fails. A `final_decode` log records the actual
state and output dtypes and the precision receipt. This mode requires FP32 final
CA and latent tensors and rejects other dtypes instead of silently casting them.

This option addresses an evaluation/export mismatch: a candidate accepted under
FP32 can acquire different atom coordinates when decoded again under mixed
precision. Matching policies does not repair an already invalid latent state,
guarantee a fold, or make native context chains exact crystal copies. Matching
policies alone is not proof that the exported atoms equal a previous accepted
proposal: final-state casting, atom-presence decisions, and formatting still
need direct checks on actual outputs. Physical
crystal QC must still expand the exported master ASU's whole atoms independently.

### Optional expanded local geometry term and itemwise guard

`generation.joint_crystal.weights.geometry_repair` defaults to `0`. When positive,
it adds the sum of four group penalties on the decoded master. Each group uses
the mean of its largest `tail_topk` dimensionless squared interval errors.
Groups are bonds, angles, planes, and chirality; an empty group contributes zero.
It covers four bond families, five backbone angles
(including O–C–N), oxygen-inclusive carbonyl planarity, peptide omega planarity,
and actual non-Gly CB handedness. Each error is divided by its declared scale
before squaring: 0.08 Å for bonds, 20 degrees for angles, sin(20 degrees) for
plane deviations, and 0.05 for the normalized chirality triple product. This
avoids numerically comparing degrees directly with Angstroms. Degenerate vectors
or planes have explicit invalid flags and a soft degeneracy penalty. These are explicit optimization
choices, not calibrated energies or Backbone Sanity acceptance thresholds.
They do not cover every chemical degree of freedom or certify a protein fold.
`objective_options.geometry_repair_pooling=grouped` is the default. The optional
`pooled` alternative selects one global top-K across all measurements; large bond
errors can then displace every angle from the repair gradient. Grouping avoids
that omission but does not make all four groups have equal gradients. This option
has no effect while `weights.geometry_repair=0`.

The opt-in `generation.joint_crystal.options.geometry_quality_guard` accepts
`off` (default), `terminal` (only final refinement), or `all` (also the selected
sampling steps). For each master bond, angle, plane and actual-CB chirality
measurement, define its error as distance outside the declared valid interval.
A candidate must not increase **any individual error**. Improvement of one item
cannot compensate for worsening another. Undefined old or new geometry fails
closed. The existing full-context atom-motion, bond-change, mask and type guards
still apply; this option does not remove them or make bad baseline geometry pass.

`geometry_guard_tolerance` is a normalized numerical tolerance, default `1e-5`
and constrained to `[0, 1e-4]`. For a bond, the default is 0.0000008 Å; for an
angle it is 0.0002 degrees. It permits floating-point noise, not a change to
physical QC. Trial logs identify failing families and up to five failed residue
indices per family, with old/new values and interval errors. All comparisons
use every item, regardless of how many are shown in the log. A guard may reject
every proposed step: that is a measured optimization failure, not evidence that
the initial structure is sound. The soft repair term supplies a direction; the
guard itself does not solve the constrained optimization problem.

For example, the following enables an experimental repair and terminal guard:

```bash
generation.joint_crystal.weights.geometry_repair=0.25 \
generation.joint_crystal.objective_options.geometry_repair_pooling=grouped \
generation.joint_crystal.options.geometry_quality_guard=terminal \
generation.joint_crystal.options.geometry_guard_tolerance=1e-5
```

This uses the same master and exact periodic atom copies as the other losses.
Context-chain geometry is excluded from the new master measurements; all-frame
motion protection remains active. Compare an otherwise identical run with both
new features disabled. Validate the independently exported final structure,
not only the precision-controlled proposal decodes or their loss values.
Validate the final decoded ASU and exact full-crystal copies independently,
including contact connectivity: eliminating overlaps by separating interfaces
does not produce a connected crystal. Default weights of zero and zero terminal
steps preserve the previous numerical path without additional AE calls.

Defaults are conservative experimental choices, not tuned parameters:

| Option | Default | Meaning |
| --- | ---: | --- |
| `active_steps` | `null` | Explicit zero-based update opportunities; null retains the original cadence. |
| `ca_projection` | `master` | Use the first CA prediction; `consensus` averages aligned frame predictions. |
| `ca_step_size` | 0.002 | Cα gradient learning rate; internal coordinates are nm. |
| `latent_step_size` | 0.02 | Latent gradient learning rate. |
| `max_ca_shift_A` | 0.05 | Maximum per-residue master Cα proposal displacement. |
| `max_latent_shift` | 0.02 | Maximum per-token latent proposal norm. |
| `max_atom_shift_A` | 0.5 | Maximum actual backbone/CB movement after decoding. |
| `max_bond_change_A` | 0.05 | Maximum change in a checked backbone bond length. |
| `backtracks` | 8 | Halvings after the first trial; both modalities share α. |

Weights are `density=1`, `repulsion=1`, `contact=0.1`, `local_geometry=1`.
Density uses Å²; local geometry mixes squared distance and dimensionless angular
and chirality penalties. This weighted sum is not a physical energy or force
field. Monitor components separately: one improving term can offset another.
Very small accepted moves do not establish a practically useful improvement.

## Clash and contact scope

Periodic repulsion enumerates **all** symmetry/lattice images within the
finite interaction range, including images outside the six conditioning frames.
Reciprocal-cell bounds support skew cells and unwrapped atoms. Exceeding the
image budget raises an error instead of truncating the crystal.

Only actual N, Cα, C, O and non-Gly Cβ atoms contribute to clash restraints.
Other sidechain atoms and nonexistent/virtual Gly Cβ atoms are excluded.
The soft thresholds are a generic 2.2 Å floor, a 3.0 Å carbon-pair floor, and
backbone radii sums (N 1.265, Cα 1.575, C 1.615, O 0.945 Å). Periodic counts are
**directed**; inverse-related pairs are both included. Intrachain repulsion
excludes atoms within three bonds in the backbone/CB topology.

`weights.intrachain_repulsion_tail` defaults to zero. When enabled, it adds the
mean of the largest `objective_options.intrachain_tail_topk` squared intrachain overlaps,
using the same thresholds and exclusions as the original local restraint.
This independent positive integer defaults to 1 (the worst pair); it does not
change the existing `tail_topk` pooling of periodic, bond or geometry terms.
Each unordered ASU atom pair appears once. If fewer than K candidate pairs exist,
the mean uses all available pairs; zero overlaps in that candidate set remain.
The enabled term performs another local neighbor search, but no extra AE call.
It prevents dilution solely by chain length, but still permits scalar-loss
tradeoffs and does not guarantee the worst pair improves. The existing
`repulsion_tail` covers periodic mates and remains a separate term.

To test only the terminal effect, keep this weight zero in `weights` and provide
`terminal_weights: {intrachain_repulsion_tail: 4.0}`. This value is an example,
not a validated recommendation. The new term still excludes 1–4 pairs and does
not repair that coverage gap or replace bond/angle restraints. Independent ASU
and full-periodic QC are unchanged.

Contacts attract selected N/Cα/C/O partner pairs using the five closest atom
pairs and three distinct residues on each side, toward ≤4.5 Å. A saturated
contact loss alone is not a valid interface: repulsion is independent. Contacts
are caller-selected, not inferred to be essential merely because a Voronoi face
exists. Neither contact area nor global 3D connectivity nor interlock topology
is certified by this loss.

## Exact atomic output and independent validation

The standard native output contains separately decoded context chains. **Do not
treat those chains as exact crystal mates**, even when their Cα coordinates are
tied. For physical analysis, use the first decoded ASU and transform every actual
atom. For example, with the controller's `spec` and native guidance `decoded`:

```python
spec.master_atoms(decoded)  # validate the master backbone/CB and token contract
length = spec.chain_length
master = decoded['atom37_coords'][0, :length]  # Angstrom, [L,37,3]
mask = decoded['atom_mask'][0, :length]
world = master - master[:, 1].mean(0) + master.new_tensor(spec.anchor)
copies = spec.expand_atoms(world)  # [F,L,37,3], exact whole-atom transforms
actual_atoms_per_copy = copies[:, mask]  # never export masked atom slots
```

These are the selected conditioning frames; use the complete space-group
operators and connected lattice neighbors for crystal validation. Preserve the
real cell, fractional operators, master position, chain labels and coordinates
when exporting to CIF. Do not label a finite expanded assembly as a fresh ASU
and expand it a second time. File export is not automatically replaced by this
experimental controller.

Validate (1) the master ASU and (2) its exact expanded connected assembly with
the independent Backbone Sanity pipeline. Separately check complete periodic
BB+CB clashes, lattice contact-graph rank/3D connectivity, and the requested
noncovalent interlocking geometry. An optimizer accepting an update is not a
crystal pass, and it cannot prove the dominant cause of previous failures.

## Tests

```bash
python -m pytest tests/guidance -q
# Optional trusted local Lightning checkpoint; never deserialize an untrusted file.
RFD4_REAL_AE_CKPT=/absolute/path/released-ae.ckpt \
  python -m pytest tests/guidance/test_crystal_real_ae.py -q -s
```

The CPU suite tests independent periodic-image and finite-difference oracles,
coordinate units/gauges, atom scope, masks, precision, token accounting, controller
rollback, and sampler integration. The opt-in real-AE checks use synthetic small
chains and exercise the released decoder and actual gradients. They do not run
a full 1200-token diffusion trajectory or measure crystal-design pass rates.

See the [validation record](joint-crystal-validation.md) for the measured results,
the test environment, and the remaining checks before campaign use.

### Optional periodic separation buffer

`objective_options.periodic_repulsion_margin_A` defaults to `0.0`. A positive,
finite margin adds that many Angstrom to the optimization targets for periodic
repulsion and its tail, and extends the neighbor search by the same amount.
It leaves the intrachain terms and the thresholds used to report
`directed_periodic_clashes` / `worst_periodic_overlap_A` unchanged. Separate
clearance diagnostics describe violations of the buffered targets. These are
optimization restraints, not a force field or a guarantee of collision-free
packing. Independent crystal QC must still use its original criteria.

A squared hinge has zero derivative at its target separation. With competing
attraction, a small overlap can remain despite an improved scalar loss. A
positive margin allows repulsion to act before the diagnostic boundary is
crossed. The appropriate margin and relative weights require paired testing;
`0.1` Angstrom is an experimental example, not a validated default.

`terminal_objective_options` defaults to `null`. Like `terminal_weights`, an
explicit mapping overrides only the named options at final refinement. Valid
keys are `tail_topk`, `intrachain_tail_topk`, `geometry_repair_pooling`, and
`periodic_repulsion_margin_A`. It cannot change the density field, cell,
frames or input atoms. For example:

```yaml
generation:
  joint_crystal:
    terminal_weights:
      density: 0.0
      contact: 1.0
    terminal_objective_options:
      periodic_repulsion_margin_A: 0.1
```

Sampling options and weights are unchanged by this mapping. The source receipt
records both sets of effective options. The buffer adds no decoder/encoder
calls, but enlarging the neighbor set can increase objective evaluation work.

### Optional component gradient attenuation

`options.gradient_balance` defaults to `'off'`. The ordinary path retains its
single backward pass. `'terminal'` enables component attenuation only during
final refinement; `'all'` also enables it at the configured active flow steps.
`options.gradient_balance_rms_floor` is a finite positive value, default `1.0`.
This is experimental and is not a replacement for the successful fixed-weight
configuration or for independent crystal QC.

The enabled path differentiates each nonzero weighted component from the same
decoded ASU and exact periodic copies. For each unweighted term it centers the
master-CA gradient and measures the RMS of scalar entries in two dimensionless
arrays: `g_ca * ca_step_size / (max_ca_shift_A / 10)` and
`g_latent * latent_step_size / max_latent_shift`. The two mean squares are added.
This is a base-step scale: it excludes the schedule/final-refinement factor,
the component weight, and the subsequent maximum-vector caps. It is not an
observed atomic displacement or a per-atom vector RMS.

Both modalities of a term share the attenuation
`floor / sqrt(floor**2 + rms**2)`. This factor is at most one, so weak residual
forces are never amplified. The configured component weight is applied after
attenuation; weights therefore still matter and the final forces need not be
equal. The combined direction then receives the existing modality step sizes,
schedule factor and motion caps.

The original weighted scalar, atom/type/mask checks, motion limits and bond
change limits still decide acceptance. Attenuation can produce a direction
that increases the original scalar; the line search must reject that proposal.
No weaker acceptance objective is substituted. Logs record every component's
gradient norms, attenuation, actual VJP count, and the original scalar's
directional derivative after motion caps. A positive derivative is a warning
about the proposal, not a reason to accept it.

```yaml
generation:
  joint_crystal:
    options:
      gradient_balance: terminal
      gradient_balance_rms_floor: 1.0
```

This adds one backward pass per active component, while reusing a single
decoder forward and its tape. It can cost substantially more time and retain
more temporary memory. Benchmark it with matched seeds and unchanged physical
QC; no runtime or quality benefit is assumed.

Keep the component definitions and units fixed when comparing settings. Scaling
a loss by a constant and inversely scaling its weight preserves the original
scalar but changes the unweighted RMS and therefore this proposal. The chosen
two-modality mean-square convention is a numerical model choice, not a physical
metric or an invariant reparameterization.
