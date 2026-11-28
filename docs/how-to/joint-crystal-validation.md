# Joint crystal controller: validation record

Validation date: 2026-11-28. Public upstream base:
`db115afc6ebd9e00157e22151dda3dea94b8f183`.

The initial checks below concern implementation correctness. The later full-flow
section records real 1200-token GPU trajectories and independent physical checks.
Neither these tests nor a successful inference process demonstrate experimental
crystallization or an improved design success rate.

## Completed checks

| Check | Result and scope |
| --- | --- |
| Focused CPU suite plus existing partial/inverse-folding regressions | 157 passed; the 5 checkpoint-dependent AE checks skipped in this invocation. |
| Real released AE/native formatter on CPU | All 5 checkpoint-dependent tests passed in a separate invocation. Two synthetic 16-token chains; no flow checkpoint or GPU. |
| Actual 1200-token sampler contract | Six 200-token frames and 32-dimensional latents, exercised through the public sampler with an analytic decoder. This is not a real-AE memory/performance benchmark. |
| Periodic mathematics | Independent brute-force image/pair oracle, skew cells, images outside the selected frames, both-end gradients and finite differences. |
| Atom scope and coordinates | Real backbone/CB only; public vocabulary, Gly CB exclusion, other-sidechain exclusion, Å/nm and global-centering checks. |
| Runtime safeguards | Joint rollback, actual masks/types, atom and bond-motion guards, outer inference/AMP contexts, RNG and precision restoration. |
| Ordinary inference | Omitted controller and explicit null produce exactly equal tensors and RNG state in the sampler regression. |
| Inputs | Hydra opt-in composition, exact token count/no padding, unsupported-mode rejection, P4₂22 schema example and multi-batch logging. |
| Style | Ruff checks and formatting for the new modules/tests; `git diff --check`. |

The final 1200-token case also checks the active-step precision-restoration record
after finalization logging; that assertion was rerun separately after its addition.

## Real decoder observations

The native formatter reproduced input Cα coordinates after the nm→Å conversion
with zero measured error. A repeated zero-step decode had zero measured atom
coordinate difference. An exact-copy diagnostic loss produced finite, nonzero
gradients to both Cα and latent tensors without changing model parameters.

For the actual combined crystal objective on the synthetic input:

| Quantity | Small-step trial |
| --- | ---: |
| Cα and latent learning rates | Both `1e-6` |
| Accepted common backtracking factor | 0.5 |
| Combined objective, before → after | 28.634224 → 28.526520 |
| Maximum master Cα displacement | 0.001170 Å |
| Maximum per-token latent displacement norm | 0.0000498335 |
| Maximum decoded backbone/CB displacement | 0.094622 Å, below the 0.5 Å guard |
| Maximum checked bond-length change | 0.035330 Å, below the 0.05 Å guard |

The factor-1 trial was rejected because a bond changed by 0.06560 Å. Larger
steps also triggered rejection in the companion test. This demonstrates that
the optimizer can accept a nonzero joint update and reject excessive movement.
The small synthetic loss decrease is **not evidence of a usable protein or of
improved crystal-design yield**. It also does not prove every loss component
improved, or that a defective baseline was repaired.

The local chirality-sign convention was independently checked against complete
alanines in the public `tests/data/1a1e.cif` fixture: normalized
`((N−CA) × (C−CA)) · (CB−CA)` was positive for all 12 inspected alanines.

## Initial CPU environment

The existing CPU container used Python 3.12.3, Torch 2.14.1+cu130, Hydra 1.3.7,
Biotite 1.6.0 and AtomWorks 3.0.3. **AtomWorks 3.0.3 is below this public
checkout's declared minimum of 3.0.4.** These are compatibility-test results in
that existing environment, not a declaration that its dependency set satisfies
the public installation requirements. No shared environment was modified.

The subsequent full-flow experiment used an isolated AtomWorks 3.0.4 overlay,
satisfying the public minimum, without modifying the shared container or source.
Quality checks used the master ASU and its exact whole-atom crystal expansion,
independent Backbone Sanity, periodic BB+CB clashes, 3D contact connectivity and
the requested geometric interlock witness. Raw independently decoded context
chains were kept as diagnostics and were not substituted for exact mates.

The opt-in real-AE test and all synthetic fixtures are included in the fork;
checkpoint weights, private campaign data and local deployment paths are not.

## Full-flow runtime regression and correction

The first real run failed on the first atomic-guidance proposal. The native
collator returns a `Batch` dataclass that provides `keys()` and string-keyed
`__getitem__`, but cannot be iterated as a mapping. Direct iteration fell back to
`batch[0]` and raised `TypeError: attribute name must be string, not 'int'`.
The recursive inference-tensor copier now iterates `value.keys()` explicitly.
This changes the copy protocol, not the guidance objective or numerical settings.

The correction passed 110 focused controller/sampler and existing partial/inverse
regressions, plus two new real-Batch tests. The latter cover the actual 1200-token
input pipeline and the native atom37 formatter with a schema-only decoder;
they do not load model weights. The real released AE is exercised separately by
the complete GPU runs. The external-input test is opt-in through
`RFD4_CRYSTAL_INPUT_CIF`; no campaign structure is included in the public fork.

## Measured paired GPU runs

Two matched seeds used the released flow and AE checkpoints, six 200-residue
frames (1200 actual tokens, no padding), 60 full sampling steps, batch size one
and `thinking_medium`. Geometry, density voxels and the master anchor were held
fixed. Each old/new pair ran sequentially on the same NVIDIA RTX PRO 6000
Blackwell Max-Q GPU; the second pair reversed execution order. Compilation was
disabled. This is a small feasibility comparison, not a yield estimate.

Both corrected joint runs completed. Each accepted four nonzero proposals; they
made 17 and 13 guidance decoder calls, respectively, including backtracking.

| Seed | Method | ASU physical check | Too-short C–N bonds | Long backbone gaps | Periodic BB+CB pairs below 2.2 Å | Accepted contact rank |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 202611281 | Old crystal pipeline | Pass | 0 | 0 | 29 | 1 |
| 202611281 | Joint controller | Fail | 5 | 0 | 103 | 0 |
| 202611282 | Old crystal pipeline | Pass | 0 | 0 | 1 | 0 |
| 202611282 | Joint controller | Fail | 2 | 0 | 28 | 0 |

None passed the complete crystal packing checks or demonstrated the specified
protein-supported interlock path. ASU peptide geometry and periodic clash counts
were worse in both pairs; contact rank did not improve. The contact rank excludes interfaces
with defined severe clashes; rank one only spans one periodic direction. Counts
are directed master-to-mate atom pairs, with inverse images counted separately.
Only N/CA/C/O and observed non-Gly CB atoms enter the clash checks. Different
clash categories overlap and must not be added.

Backbone Sanity calls short and long abnormal bonds `n_chain_breaks`. Coordinate
auditing found short peptide bonds here, not long chain discontinuities. One of
the five first-seed findings is close enough to the 1.1 Å lower threshold to be
sensitive to three-decimal coordinate export; the other four, and both
second-seed findings, exceed that rounding uncertainty. The old exporter carried
zero occupancy from template atoms at the first residue; those verified generated
atoms received an audited metadata-only correction for QC. Coordinates and raw
files were unchanged. Joint outputs did not have that occupancy defect.

The public controller-null output at seed 202611281 already had 11 short C–N
bonds. The joint output had five, whereas the old crystal pipeline had zero.
Thus the short-bond defect cannot simply be attributed to the added joint
proposals. Ordinary public inference and the old crystal pipeline are distinct
baselines with different conditioning.

In the second joint output, two raw context chains also differed from the master
in sequence/atom identity. The native six-chain output is therefore not an exact
crystallographic assembly. The quality evaluation consistently uses one master
ASU and its exact whole-atom copies, with native-chain discrepancies reported
separately.

| Measurement, mean of two runs | Old crystal pipeline | Joint controller |
| --- | ---: | ---: |
| Python process wall time, including model loading/export | 307.996 s | 301.594 s |
| Full sampler wall time | 276.107 s | 275.934 s |
| Main-process peak RAM | 6.929 GiB | 6.841 GiB |
| GPU driver sampled peak memory | 20.970 GiB | 20.939 GiB |

Inference process time excludes queueing, outer container startup and subsequent
CPU quality checks. RAM is `RUSAGE_SELF.ru_maxrss`, not aggregate process-tree
memory. GPU driver memory is sampled every second and may miss brief peaks;
PyTorch allocator peaks are tracked separately. Sampler time and memory were
essentially unchanged at this sample size. The approximately 2.1% lower mean
end-to-end time is not evidence of a stable speedup.

The same-seed public controller-null resource control took 291.043 s end-to-end
and 265.399 s in the sampler, with 6.847 GiB main-process peak RAM and 20.908 GiB
sampled GPU driver peak. Relative to this single run, enabling the joint
controller added about 4.36% end-to-end time, 4.35% sampler time and 0.031 GiB
sampled GPU memory. This measures opt-in controller overhead, not an equivalent
crystal-design quality comparison.

## Interpretation limits and next controlled comparisons

The old crystal pipeline and this public joint controller are different complete
methods. In the measured inputs, the old pipeline explicitly supplied a shared
molecule entity and chain-centroid conditioning; the public unconditioned input
assigned separate entities and did not supply the centroid condition. The
density objective and its cadence also differ. The same numerical seed does not
guarantee identical random-number consumption across different pipelines.
Matched seeds, checkpoints, geometry and token counts therefore do not make this
a single-variable test of joint Cα/latent gradients. The controller-null run is an ordinary-inference
resource control, not an equivalent crystal-design baseline.

For this 60-step configuration, the default guidance window follows Cα time and
activates at steps 5, 10, 15 and 20 (zero-based). The corresponding latent times
are approximately 0.0165, 0.0508, 0.1038 and 0.1755. There are another 39 integration
steps after the last atomic proposal; hard Cα symmetry projection continues.
This establishes a late atomic-correction coverage gap, not its causal effect on
quality. Early latent time still produces a prediction of the clean structure.

A successful proposal only lowers the combined scalar objective within movement
guards. It need not lower every term or pass final physical checks. In the first
run, the weighted density term was over 98% of the later active-step objective
value; one accepted step slightly increased local geometry loss. Objective-value
fractions do not establish gradient dominance. The bond-motion guard limits a
change in length, not the absolute validity of every bond.

Before larger campaigns, align entity/centroid conditioning and compare explicit
controls for guidance timing and loss scale. Record component gradient norms,
absolute bond outliers, exact periodic collisions and contact-network rank. An
explicit `active_steps` schedule uses a constant multiplier, whereas the default
window uses a sine envelope; comparing them changes both timing and amplitude
unless the control also uses an explicit schedule. These are proposed follow-up
experiments, not improvements demonstrated by the current runs.
