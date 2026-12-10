# tiltedsbi

C++ simulation and approximate Bayesian computation for multivariate stochastic
differential equations, with Python training of neural summary statistics.
The package provides Lamperti-based coordinate splitting, noise–drift–noise
(NDN) splitting, and forward and exponentially tilted ABC–SMC.

Software developed by **Petar Jovanovski** at Lund University.

Accompanying paper: P. Jovanovski, A. Golightly, U. Picchini and M. Tamborrino,
[Exponentially Tilted SBI and Splitting Methods for Conditionally Affine
Square-Root Diffusions](https://arxiv.org/html/2612.00208v1).

## Preserving oscillations

![Lotka–Volterra oscillations: Euler–Maruyama and Strang splitting](assets/lv_oscillation_preservation.png)

Lotka–Volterra phase portraits from the paper's saved coupled trajectories.
Columns increase the integration step; all six main panels share zoomed axes.
Insets show the full coarse Euler–Maruyama paths beyond the zoom.
Dashed curves are a fine-step Euler–Maruyama reference. Splitting retains the
oscillatory orbit as the coarse Euler–Maruyama path departs from it.

The C++ example specifies the model, parameters and coordinate schedule:

```cpp
using Model = sim::LotkaVolterra;
using Schedule = sim::Schedule<sim::HalfBlock<0>,
                               sim::FullBlock<1>, sim::HalfBlock<0>>;
const double parameters[] = {0.5, 0.0025, 0.3};
const std::array<double, 2> initial_state = {100.0, 100.0};

// ScalarStrang applies half drift → noise → half drift in Lamperti space.
auto step = [](double *state, double h, const double *increments,
               const double *parameters) {
  sim::substep_halves<Model, ScalarStrang, Schedule>(
      state, h, increments, parameters);
};
const auto trajectory = sim::solve_halves<Model>(
    step, noise, parameters, initial_state, 50.0, 0.5, 1);
```

[Complete C++ example](examples/lotka_volterra/oscillations.cpp), including
`ScalarStrang`, shared fine Brownian increments, both integrators and CSV output.
Build and run `example_lv_oscillations` to generate trajectories; no plotting
code is needed in the C++ program.

## Posterior marginals versus simulations

![LV marginal posteriors at successive simulation budgets](assets/lv_marginals_by_simulations.png)

Saved Lotka–Volterra results from the paper: **tilted ABC–SMC (orange)** and
**forward ABC–SMC (blue)**, five runs each. Black is the final forward reference;
the dotted line marks the true parameter. Each panel reports the simulation
budgets for tilted (T) and forward (F), in millions. Both methods use the same
splitting scheme, 10,000 particles and 50 simulations per parameter. The budgets
are reported separately where they differ; each curve uses the latest completed
round within its budget. Horizontal ranges narrow across panels to show
contraction. **No inference was rerun.**

With the simulator, summary network and calibration loaded, the current C++ API
supports both samplers:

```cpp
abc::ParamConfig prior;
prior.parameter_template.resize(3);
prior.parameter_template << 0.5, 0.0025, 0.3;
prior.inferred_indices = {1}; // Infer theta2; keep theta1 and theta3 fixed.
prior.prior = {{0.0005, 0.01}};

// settings contains particle count, simulations per parameter and tolerance.
const auto forward = abc::forward_abc_smc(
    prior, calibration, settings, simulate, summarize);
const auto tilted = abc::tilted_abc_smc(
    prior, calibration, settings, simulate, summarize);
```

[Complete learned-summary C++ example](examples/abc_smc.cpp), including loading,
simulation callbacks and saving particles. Its small settings illustrate the
current API; the figure uses the archived paper experiment.
[Figure sources](assets/README.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `include/sim/` | Models, numerical steppers, splitting schedules, Brownian increments and observation handling. |
| `include/abc/` | Priors, Gaussian proposals, summary whitening, tilting calibration, ABC–SMC and output. |
| `examples/` | Editable simulation, training and inference examples. |
| `experiments/` | Paper drivers and reproduction scripts, organized by model and task. |
| `scripts/training/` | Shared Python summary-network trainer. |

## Installation and building

Requirements: a C++17 compiler, CMake ≥ 3.12 and Eigen. Install Eigen with
`brew install eigen` on macOS or `sudo apt-get install libeigen3-dev` on Ubuntu.
Python training and plotting dependencies are listed in `requirements.txt`.

```bash
python3 -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

This builds the examples. Learned-summary inference also requires libtorch,
which can be supplied by the Python PyTorch installation:

```bash
cmake -S . -B build-torch -DCMAKE_BUILD_TYPE=Release -DUSE_TORCH=ON \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build-torch -j 4
```

For PyTorch releases whose headers require C++20, add
`-DCMAKE_CXX_STANDARD=20`. On Linux, make the PyTorch `lib/` directory available
through `LD_LIBRARY_PATH` when running the executables.

## Lotka–Volterra: simulate, train, infer

Run from the repository root. Settings live inside the example source files;
the executables take no arguments.

```bash
./build/example_lv_trajectory
python3 examples/lotka_volterra/plot_trajectory.py
./build/example_lv_prior_predictive
python3 examples/lotka_volterra/train_summary.py
./build-torch/example_lv_learned_inference
```

`trajectory.cpp` specifies the model, parameters, integrator and observation
grid. `prior_predictive.cpp` specifies the prior and generates training pairs.
`train_summary.py` trains and exports the summary network. Finally,
`learned_inference.cpp` loads the observations and network and runs forward
ABC–SMC. These small examples illustrate usage rather than reproduce the paper.

For an inference example without Torch, run `./build/example_lv_inference`,
then `python3 examples/lotka_volterra/plot_marginals.py`. To plot learned-summary
results, change that plotting script's directory to
`data/lv_example/learned_posterior/`. See the [examples](examples/README.md)
for the four models and configurable paths.

## Main ABC headers

All names below are in the `abc` namespace. See the [examples](examples/README.md) for usage.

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

`sim/symbolic/casr_analysis.hpp` uses SymbolicC++ to identify conditionally affine drift/variance from symbolic propensities and stoichiometry, then generate numerical C++ model headers. SymbolicC++ is an optional build-time dependency; generated solvers do not use symbols. The four-model example identifies LV and repressilator CASR coordinates, flags NF-κB's clipped `Kn` equation, and separates HH's voltage ODE from its three stochastic gates. See [the generator example](examples/symbolic/README.md) for setup and assumptions.

## Reproducing the paper

Paper executables are enabled separately:

```bash
cmake -S . -B build-torch -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_EXPERIMENTS=ON -DUSE_TORCH=ON \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build-torch -j 4
```

`experiments/cluster/` contains the Slurm launchers. Before submitting, set
`PROJECT` to the repository root and adapt the account, partition, Python
virtual environment and modules in `cluster_environment.sh` and the job scripts.
Drivers expose their settings through `--help`; launchers specify the paper's
priors, observation designs, step sizes and random seeds. Numerical settings
are inside the scripts rather than encoded in their filenames.

Each inference workflow follows the same stages: generate prior-predictive
data, train a summary network (or compute HH's handwritten summaries), fit
summary whitening, and run ABC–SMC. Tilted inference additionally calibrates
τ using independent summaries at selected prior parameters. Training and
inference settings belong to each study and should be kept together.

### Inferential stability — Section 5.1

These runs compare numerical schemes and step sizes while using a summary
network trained on fine-step simulations. HH instead uses voltage summaries.

| Model | Preparation and inference | Plotting script in `experiments/plotting/` |
| --- | --- | --- |
| Hodgkin–Huxley | `submit_hodgkin_huxley_stability.sh` | `plot_hodgkin_huxley_posterior_stability.py --methods em,ls,lt` |
| Lotka–Volterra | `submit_lotka_volterra_stability.sh` | `plot_lotka_volterra_posterior_stability.py` |
| Repressilator | `submit_repressilator_stability_training.sh`, followed by `submit_stability_posteriors.sh` | `plot_repressilator_posterior_stability.py` |
| NF-κB | `submit_nfkb_stability_training.sh`, followed by `submit_stability_posteriors.sh` | `plot_nfkb_retrained_posterior_stability.py` |

The shared posterior launcher accepts `REP_TRAIN_JOB` and `NFKB_TRAIN_JOB`
for training dependencies. It submits both models for `SEED=42` by default; repeat with
`SEED=43`, `44`, `45` and `46` for the other replicates. Summary-accuracy launchers and plots are also provided for HH and
NF-κB. Saved simulation outputs are not distributed with the repository.

### Tilted ABC–SMC — Section 5.2

For each model, forward and tilted inference use the same numerical scheme.
Prepare the data, network and calibration before submitting the comparisons.
All shell filenames below are in `experiments/cluster/`.

| Model | Preparation stages | Plotting script in `experiments/plotting/` |
| --- | --- | --- |
| Lotka–Volterra | `prepare_lotka_volterra_tilting.sh`, with `STAGE=prepare`, then `train`, then `calibrate` | `plot_lotka_volterra_tilting.py` |
| Repressilator | `prepare_repressilator_tilting_data.sh` → `train_repressilator_tilting_summary.sh` → `fit_repressilator_tilting_whitening.sh` → `select_repressilator_initial_tolerance.sh` → `calibrate_repressilator_tilting.sh` | `plot_repressilator_posterior_contraction.py` |
| NF-κB | `submit_nfkb_tilting_preparation.sh` submits preparation, training and calibration with dependencies | `plot_nfkb_posterior_contraction.py` |

For example, submit each Repressilator stage only after the previous stage has
finished successfully. Once all three model calibrations are ready:

```bash
export PROJECT="$PWD"
bash experiments/cluster/submit_tilting_comparisons.sh
```

This submits five forward and five tilted runs per model using the configured
seeds. The contraction plots select the paper's saved runs by default; no
historical run-selection flag is needed. Run plotting commands from the
repository root and match their input directories to the generated outputs:

```bash
python3 experiments/plotting/plot_lotka_volterra_tilting.py
python3 experiments/plotting/plot_repressilator_posterior_contraction.py
python3 experiments/plotting/plot_nfkb_posterior_contraction.py
```

The plotting scripts use the existing saved-output directory conventions.
Renaming the scripts does not rename datasets or change simulation settings.
New stochastic runs need not reproduce the published numerical values exactly.

## Citation

For the methods, cite the [paper](https://arxiv.org/html/2612.00208v1):

```bibtex
@article{jovanovski2026tilted,
  title = {Exponentially Tilted SBI and Splitting Methods for Conditionally Affine Square-Root Diffusions},
  author = {Jovanovski, Petar and Golightly, Andrew and Picchini, Umberto and Tamborrino, Massimiliano},
  year = {2026},
  eprint = {2612.00208},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/html/2612.00208v1}
}
```

Software authorship is recorded separately in `CITATION.cff`.

## License

MIT, see [LICENSE](LICENSE).
