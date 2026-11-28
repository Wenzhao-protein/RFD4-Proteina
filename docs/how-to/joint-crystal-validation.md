# Joint crystal controller: validation record

Validation date: 2026-11-28. Public upstream base:
`db115afc6ebd9e00157e22151dda3dea94b8f183`.

This record concerns implementation correctness. No complete flow-model design,
crystal pass rate, interlock success, or experimental crystallization was measured.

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

## Environment and remaining validation

The existing CPU container used Python 3.12.3, Torch 2.14.1+cu130, Hydra 1.3.7,
Biotite 1.6.0 and AtomWorks 3.0.3. **AtomWorks 3.0.3 is below this public
checkout's declared minimum of 3.0.4.** These are compatibility-test results in
that existing environment, not a declaration that its dependency set satisfies
the public installation requirements. No shared environment was modified.

Before campaign use, repeat in a dependency-compliant environment and run a
representative complete trajectory at the intended token count. Then compare
matched-seed baseline and guided outputs using the master ASU and its exact
whole-atom crystal expansion, independent Backbone Sanity, periodic BB+CB clash
checks, 3D contact connectivity and the requested interlock criteria. Raw
independently decoded context chains must not be substituted for exact mates.

The opt-in real-AE test and all synthetic fixtures are included in the fork;
checkpoint weights, private campaign data and local deployment paths are not.
