# Exponentially Tilted SBI and Splitting Methods for Square-Root Diffusions

Code accompanying the paper

> P. Jovanovski, A. Golightly, U. Picchini, M. Tamborrino.
> *Exponentially Tilted SBI and Splitting Methods for Square-Root Diffusions.* 2026.

The repository contains two header-only C++17 components and the drivers and
scripts used to produce every figure and table in the paper:

1. **Structure-preserving splitting for conditionally affine square-root (CASR)
   SDEs**: Lamperti-based splitting for chemical Langevin equations and a
   stochastic Hodgkin–Huxley model (`include/sim/`).
2. **Exponentially tilted ABC–SMC** with the full-bank likelihood estimator, the
   free-energy lookahead parameter proposal, the tilt-weighted tolerance update
   and automatic calibration of the tilting scale (`include/abc/`).

## Repository layout

Start with the [editable examples](examples/README.md) for model setup,
explicit splitting schedules, separate network training, and forward or tilted
ABC--SMC. The small examples and inference smoke checks run through CTest.

| Path | Contents |
| --- | --- |
| `include/sim/` | CASR ↔ Lamperti maps and splitting steppers (`casr_steppers.hpp`, `splitting.hpp`), drift–diffusion (kick–drift–kick) splitting (`noise_drift_noise.hpp`), noise generators, time stepping (`solvers.hpp`), boundary handling, and the models: Lotka–Volterra, repressilator, NF-κB, Hodgkin–Huxley. |
| `include/abc/` | Bank ABC–SMC (`abc_smc.hpp`), summary whitening (`summary_whitening.hpp`), calibration I/O (`summary_io.hpp`), tilting-scale calibration (`tau_calibration.hpp`), Gaussian mixture kernels, TorchScript summary wrapper. |
| `experiments/<model>/` | Command-line drivers: data preparation, calibration, inference, numerical comparisons. `*_common.hpp` holds each model's solvers shared by its drivers. |
| `scripts/training/` | Summary-network training (shared by the learned-summary models). |
| `scripts/plotting/` | Plotting scripts for the paper figures. |
| `scripts/calibration/` | Initial-tolerance selection utility. |
| `scripts/cluster/` | The Slurm scripts for the paper runs (see below). |
| `tests/` | Unit tests for the bank likelihood, the tilting quantities, the NF-κB K<sub>n</sub> drift flow and the proposal sampler. |
| `results/tilted_sbi/` | The numerical tables behind the tilted-SBI section (median errors per budget, forward first-passage budgets, terminal run statistics). |

## Lotka–Volterra: simulate, train, infer

Settings are inside the example source files; executables take no arguments.
Run from the repository root:

```bash
cmake -S . -B build
cmake --build build --target example_lv_trajectory example_lv_prior_predictive example_lv_inference -j 4
./build/example_lv_trajectory
python3 examples/lotka_volterra/plot_trajectory.py
./build/example_lv_prior_predictive
python3 examples/lotka_volterra/train_summary.py
```

`trajectory.cpp` instantiates the model and chooses the splitting schedule.
`prior_predictive.cpp` specifies the uniform prior and generates training pairs;
`train_summary.py` trains and exports the summary network using Python Lightning.
The defaults are small demonstrations, not paper experiments.

For inference using that network, configure with libtorch as below, then:

```bash
cmake --build build-torch --target example_lv_learned_inference -j 4
./build-torch/example_lv_learned_inference
```

This forward ABC–SMC example loads `data/lv_example/observed.csv`, fits whitening
from the training summaries, and saves weighted particles under
`data/lv_example/learned_posterior/`. Set `directory` in
`examples/lotka_volterra/plot_marginals.py` to that folder to plot them.
Alternatively, `./build/example_lv_inference` runs without Torch using handwritten
summaries; then run `python3 examples/lotka_volterra/plot_marginals.py` unchanged.
The [LV example guide](examples/lotka_volterra/README.md) lists the files.

## Requirements

- A C++17 compiler and CMake ≥ 3.12 (tested with GCC 11.4 and 13.3, CMake 3.28).
- Eigen (on macOS: `brew install eigen`).
- **libtorch** for the learned-summary pipelines (Lotka–Volterra, repressilator,
  NF-κB). The Hodgkin–Huxley pipeline uses hand-written summaries and does not
  need it. The libtorch shipped with the PyTorch Python package is sufficient.
- Python 3 with the packages in `requirements.txt` (versions as used; Python 3.14)
  for training the summary networks and plotting.

## Building

Without libtorch (simulators, Hodgkin–Huxley pipeline, tests):

```bash
cmake -S . -B build
cmake --build build -j
(cd build && ctest)
```

With libtorch (needed for the learned-summary pipelines):

```bash
TORCH_CMAKE=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake -S . -B build-torch -DUSE_TORCH=ON -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-torch -j
```

The paper used PyTorch 2.10 with C++17. Newer PyTorch releases require C++20
in their headers. For those, add `-DCMAKE_CXX_STANDARD=20` (the code compiles
under both standards). On Linux, add the PyTorch `lib/` directory to
`LD_LIBRARY_PATH` at run time.
Drivers print their options with `--help`. Drivers that need libtorch stop
with an explicit message when built without it.

## Main ABC headers

All names below are in the `abc` namespace. See the [examples](examples/README.md) for usage and the [user guide](docs/user_guide.tex) for details.

| Header | Main types and functions |
| --- | --- |
| `param_config.hpp` | `UniformPrior`, `ParamConfig`, `Particle`: parameters, independent uniform priors and weighted particles. |
| `mvn_kernel.hpp` | `MVNKernel`, `GaussianMixtureProposal`: Gaussian sampling and proposal-density evaluation. |
| `summary_whitening.hpp` | `SummaryWhitening` stores the fitted mean and Cholesky factor. `fit_summary_whitening` fits them; `whiten_one` transforms one summary vector; `whiten_rows` transforms a matrix with one summary per row. `euclidean_q_rows` computes squared distances to the observed summary. |
| `neural_summary.hpp` | `NeuralSummary`, `summarize_paths`, `preprocess_paths`: TorchScript summaries and preprocessing. |
| `tau_calibration.hpp` | `TauCalibrationConfig`, `calibrate_tau`: calibrate a fixed tilting scale. `compute_tilted_weights` supplies the exponential weights shared with inference. |
| `abc_smc.hpp` | `ABCSMCConfig`, `InferenceResult`, `forward_abc_smc`, `tilted_abc_smc`: matching forward/tilted interfaces for calibrated summaries or custom summary/distance callbacks. |
| `statistics.hpp` | `normalize_log_weights`, `particle_ess`, `posterior_moments`: normalized weights, particle ESS and posterior means/SDs. |
| `inference_output.hpp` | `write_round_files`, `write_round_summary_csv`: save particles and round diagnostics. |

Whitening uses the full covariance by default; optional diagonal whitening standardizes each coordinate separately. Both whitening functions reuse the fitted transformation without estimating it again.

## Observation model

`sim::observe_trajectory` in `sim/observation.hpp` selects observable components and optionally adds independent Gaussian measurement noise:

```cpp
// Six-state repressilator: observe P1, P2 and P3 (zero-based indices).
auto observed = sim::observe_trajectory(trajectory, 6, {1, 3, 5}, 5.0, seed);
```

Input and output are component-major. The selected components appear in the requested order; `measurement_sd = 0.0` performs selection without noise. The observation seed is supplied separately from the simulator's Brownian noise. Measurement noise is not clipped at zero.

## Brownian increments

`sim/noise.hpp` provides two interchangeable noise sources:

- `BrownianNoise` generates fresh Gaussian increments during simulation. After `set_step_size(h)`, `next_full` draws increments with variance `h`; `next_halves` draws two independent sets with variance `h/2` each.
- `StoredBrownianNoise` replays a stored fine Brownian path and forms coarser increments by summing consecutive fine increments. Use it to compare methods or step sizes along the same Brownian path. `reset()` replays the path; `set_coarsening_factor(k)` groups `k` fine increments per coarse half-step and resets the position.

`generate_base_half_increments` creates the fine increments. Stored noise is never rescaled by `set_step_size`: if each fine increment spans `dt`, factor `k` corresponds to a full step of `2*k*dt`. Using the same seed with fresh noise alone does not ensure coupling across different time steps.

## Optional symbolic model construction

`sim/symbolic/casr_analysis.hpp` uses SymbolicC++ to identify conditionally affine drift/variance from symbolic propensities and stoichiometry, then generate numerical C++ model headers. SymbolicC++ is an optional build-time dependency; generated solvers do not use symbols. The four-model example identifies LV and repressilator CASR coordinates, flags NF-κB's clipped `Kn` equation, and separates HH's voltage ODE from its three stochastic gates. See [the generator example](examples/symbolic/README.md) for setup, assumptions and tests.

## Where the paper's method lives in the code

| Paper | Code |
| --- | --- |
| Full-bank likelihood estimator, eq. (full-bank-estimator) | `evaluate_abc` and `evaluate_squared_distances` in `abc/abc_smc.hpp` |
| Tilt weights ρ, free energy −log Ẑ | `compute_tilted_weights` and `evaluate_squared_distances` |
| Lookahead ancestor weights and proposal, eqs. (lookahead-ancestor-weights)–(lookahead-complete-weight-unnormalized) | `tilted_ancestor_weights`; `GaussianMixtureProposal::sample` and `log_density` |
| Tilt-weighted tolerance update, eq. (distance-choice) | `weighted_accepted_squared_distance`; `next_threshold` with `ThresholdRule::TiltWeightedAcceptedDistance` |
| Calibration of the tilting scale | `find_tau_root` and `summarize_tau` in `abc/tau_calibration.hpp` |
| Lamperti splitting of CASR coordinates | `casr_to_lamperti`, `step_ode_sde_ode` in `sim/casr_steppers.hpp`; schedules in `sim/splitting.hpp` |
| Drift–diffusion splitting (NDN) for NF-κB | `NFkB::ndn_drift_operator` (exact affine drift sweeps) in `sim/models/nfkb.hpp`, between two half-step diffusion kicks (`simulate_noise_drift_noise` in `experiments/nfkb/inference/nfkb_common.hpp`) |
| Absorption at zero in Lamperti coordinates | the `alpha = gamma = 0` stopping rule in `sim/casr_steppers.hpp` |

The tilted runs of Section 5.1 use `guided_abc_smc` (in `abc_smc.hpp`) with
`--threshold-rule rho-weighted-accepted-mean --parameter-guidance` (the exponent
on Ẑ is λ = 1, as in the paper), `--min-acceptance 0.015 --cap-factor 200`. The
forward baselines use the same driver with `--threshold-rule distance-median`
and no `--parameter-guidance`. Each round proposes until `--particles` proposals
have a positive likelihood estimate or `cap-factor × particles` proposals were
made; a run stops when the acceptance rate falls below `--min-acceptance`.

The code contains only what the paper's runs use. Exploratory variants
(summary-space resampling, other tolerance controllers and threshold rules,
alternative solvers, observation models and summary modes) were removed.

**Units of the tilting scale.** The code stores and reads the *squared* scale
τ² (`c_selected` in calibration files, `tau_squared_internal` in the
calibration output). The paper reports τ. The calibrated values are

| Model | Calibration parameters | Summaries per parameter | τ² (code) | τ (paper) |
| --- | ---: | ---: | ---: | ---: |
| Lotka–Volterra (θ₂) | 500 | 50 | 0.000377618 | 0.0194 |
| Repressilator | 100 | 50 | 0.0216745 | 0.1472 |
| NF-κB | 500 | 50 | 0.192634 | 0.4389 |

The [release verification record](results/release_verification.md) describes
the small Cosmos checks and the differences from the historical implementation.

## Versions

The tag `paper` archives the initial release before the two numerical corrections
below. Current code includes both corrections. Regenerating figures from saved
particles uses the original inference outputs. New inference runs with the
corrected code can produce different numerical results.

- **Proposal sampler** (`draw_proposals` in `abc/abc_smc.hpp`, used by
  `guided_abc_smc`: the Section 5.1 runs and the Hodgkin–Huxley runs of
  Section 5.2). The paper version draws the ancestors by systematic
  resampling and then retries the Gaussian perturbation of the *same* ancestor
  until it falls inside the prior. That samples each mixture component truncated
  separately, which is not the density `mixture_log_q` assigns in the importance
  weight. The fix redraws the ancestor on every attempt, so accepted draws follow
  the mixture restricted to the prior.
- **NF-κB K<sub>n</sub> drift flow** (`kn_drift_flow` in `sim/models/nfkb.hpp`,
  used by the NDN kick–drift–kick solver). The activation term of K<sub>n</sub> is
  proportional to `max(0, TIKK·Ω − Kn − Ka)`, so its drift is piecewise affine
  with a kink. The paper version linearised it with a finite-difference slope at
  0 and 1, which is wrong past the kink. The fix integrates the piecewise flow
  exactly (checked against RK4 in `tests/test_nfkb_paired_pipeline.cpp`). This
  affects every NF-κB kick–drift–kick simulation: the tilted-SBI data, training
  set and runs, and the NDN arms of Section 5.2.

## Reproducing the paper

The experiments ran on a Slurm cluster. `scripts/cluster/` holds the scripts,
updated to the command lines of this code. To use them elsewhere, change the `#SBATCH -A`/`-p` lines and the
module setup in `casr_env.sh`. Each script documents its parameters at the top
and accepts overrides through environment variables. The plotting scripts read
the run outputs from `data/...` paths relative to the repository root. The
simulation outputs themselves (~14 GB) are not part of this repository.

### Tilted SBI (Section 5.1)

All three models follow the same sequence: simulate prior-predictive data →
train the summary network → whiten summaries → calibrate τ → run tilted and
forward ABC–SMC → plot.

| Model | Pipeline | Final runs | Figure script |
| --- | --- | --- | --- |
| Lotka–Volterra | `run_lv_theta2_tilting_stage.sh` with `STAGE=prepare`, `train`, `calibrate` (`lv_prepare_data`, `train_nfkb_lightning.py`, `lv_fit_whitening`, `lv_calibrate_tau`) | `run_lv_tilted_abc.sh` | `plot_lv_theta2_mechanism_early_contraction.py` (profile `sigma10-no-resampling`) |
| Repressilator | `run_rep_prepare_data_K20_wide.sh` → `train_rep_nn_K20_wide.sh` → `run_rep_fit_whitening_K20_wide.sh` → `run_rep_find_threshold_K20_wide.sh` → `run_rep_calibrate_tau_K20_wide.sh` | `run_rep_tilted_abc.sh` | `plot_rep_parameter_guidance_2d_selected_budgets.py --no-resampling` |
| NF-κB | `submit_nfkb_tilting_pipeline.sh` (prepare → train → calibrate) | `run_nfkb_tilted_abc.sh` | `plot_nfkb_parameter_guidance_3x5_selected_budgets.py --no-resampling` |

`submit_tilted_abc_runs.sh` submits all runs: `RUN_KIND=tilted` with seeds 71–75
for every model, and `RUN_KIND=forward` with seeds 60–64 (LV), 53–57
(repressilator) and 61–65 (NF-κB).

The reference posteriors are the final populations of forward seeds 60 (LV),
53 (repressilator) and 61 (NF-κB). `results/tilted_sbi/` holds the median
errors, forward first-passage budgets and terminal statistics quoted in the text;
the script that computed them from the run outputs is not included.

### Inferential stability (Section 5.2)

| Model | Pipeline | Inference driver | Figure script |
| --- | --- | --- | --- |
| Hodgkin–Huxley | `submit_hh_rejection_bankavg_pipeline.sh` (`generate_hh_observed`, `hh_prepare_summary_data`, `hh_fit_whitening`) | `hh_guided_abc_smc` via `run_hh_rejection_bankavg_standardized.sh` | `plot_hh_rejectionavg_multiseed_kde.py --methods em,ls,lt` |
| Hodgkin–Huxley (summary error vs h) | `run_hh_summary_native_N200.slurm` | `hh_compare` | `plot_hh_summary_rmse_pub.py` |
| NF-κB | `submit_nfkb_summary_retrain_N1M_A10000.sh` | `nfkb_abc_experiment` via `submit_summary_retrained_posterior_runs.sh`; `nfkb_summary_stability` | `plot_nfkb_summary_retrained_posteriors.py` (`PAPER_3X4=1`), `plot_nfkb_summary_stability.py` |
| Lotka–Volterra | `submit_lv_obsdt2_A10000_N300k_p50_pipeline.sh` | `abc_experiment` via `run_lv_bankavg_repeat_task.sh` | `plot_lv_bankavg_corrected_kde.py` |
| Repressilator | `submit_repressilator_summary_retrain_N1M_A10000.sh` | `repressilator_abc_experiment` via `run_rep_summary_retrained_repeat_task.sh` | `plot_repressilator_bankavg_corrected_kde.py` |

## Notes

- **NF-κB initial state.** `NFkB::default_x0_counts` sets
  `NIp = TNFKB·Ω − Nc − NIc − Nn + NIn`. Exact conservation of total NF-κB
  would subtract `NIn`. All published results use the formula as written, which
  makes the initial total NF-κB equal to `TNFKB·Ω + 2·NIn(0)`. It is kept
  unchanged so the code reproduces the paper.
- **Lotka–Volterra Milstein reference.** `sim/milstein_lv.hpp` approximates
  the iterated Itô integrals with Wiktorsson's method. An earlier version halved
  the Lévy area; this is fixed here. The scheme is selected by
  `abc_experiment --method milstein` and is not used for any result in the paper.
- **Repressilator measurement noise.** The tilted-SBI data and training set
  (`rep_prepare_data_K20`) include N(0, 5²) measurement noise, but the τ
  calibration and the ABC-SMC banks simulate the proteins without it. The
  paper's results were produced this way.
- **Acceptance rate.** In `forward_bank_abc_smc`, proposals that fall outside
  the prior support count as attempts. In `guided_abc_smc` they are redrawn.
  The tilted and forward runs of Section 5.1 both use `guided_abc_smc`, so their
  acceptance rates and stopping rule are directly comparable.

## Citation

```bibtex
@article{jovanovski2026tilted,
  title  = {Exponentially Tilted {SBI} and Splitting Methods for Square-Root Diffusions},
  author = {Jovanovski, Petar and Golightly, Andrew and Picchini, Umberto and Tamborrino, Massimiliano},
  year   = {2026}
}
```

## License

MIT, see `LICENSE`.
