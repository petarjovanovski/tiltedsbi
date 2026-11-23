# Release verification

Checked on 23 November 2026 against the existing Cosmos project and saved
observations, calibration files, networks and run metadata. Full paper experiments
were represented by small smoke runs using the same entry points.

## Checks completed

- The complete release builds without Torch on macOS and with CPU libtorch 2.8
  on Cosmos under GCC 12.3. All five CTest checks pass in both builds.
- `test_inference_smoke` runs forward and tilted ABC-SMC for three rounds, using
  P=1 and P=5. One and two workers produce exactly equal particles, weights,
  posterior means and trajectory counts. Weights are finite, nonnegative and
  normalized, and particles remain inside the prior.
- LV, Repressilator and NF-kB tilting drivers each complete two rounds in forward
  and tilted modes using their saved TorchScript networks and calibrations.
  Each smoke run uses 16 particles and P=2.
- Inferential-accuracy entry points complete two rounds with 16 particles and
  P=2 for LV (EuM, Strang, LT, NDN), Repressilator (EuM, splitting), NF-kB
  (EuM, NDN), and HH (EuM, Strang, LT, split Milstein).
- Both modes of `example_abc_smc` complete three rounds against the saved LV
  network. All 20 inference smoke outputs have finite, nonnegative, normalized
  particle weights in each round.
- A 64-trajectory LV dataset is generated, then the separate training launcher
  trains for one CPU epoch and exports TorchScript and metadata. A check evaluates
  the exported network with a finite output of shape `(1, 1)`.
- Restored Repressilator plotting helpers return exactly the same KDE grid,
  HPD threshold and parameter limits as the original local helper functions on
  a fixed synthetic particle cloud. Python and shell syntax checks pass.

## Comparison with the Cosmos source

Identical seeded trajectory tests were compiled on the same machine against
both source trees. All observed coordinates were compared over the short paths.

| Integrator | Largest absolute difference |
| --- | ---: |
| LV EuM and Lamperti Strang | 0 |
| Repressilator EuM and Lamperti Strang | 0 |
| HH EuM and Lamperti Strang | 0 |
| NF-kB EuM | 0 |
| NF-kB NDN | 0.008100151804512734 |

The NF-kB NDN difference is caused by the corrected piecewise K_n drift flow
already documented in the README. The release retains that correction and the
corrected mixture proposal sampler. These checks establish working entry points
and the stated local comparisons. They do not establish equality of new
posteriors or runtime statistics with every historical paper result.

The saved calibration records confirm 500 LV parameters, 100 Repressilator
parameters, and 500 NF-kB parameters, with 50 summaries per parameter. Their
stored squared tilting scales are 0.000377618, 0.0216745 and 0.192634.

The existing Repressilator observation-noise discrepancy and NF-kB initial-state
convention remain documented in the main README. The smoke checks use those
existing conventions.
