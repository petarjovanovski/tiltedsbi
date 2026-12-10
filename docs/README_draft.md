# Tilted SBI and splitting methods

C++ tools for SDE simulation and forward or exponentially tilted ABC–SMC, with examples for Lotka–Volterra, the repressilator, NF-κB and stochastic Hodgkin–Huxley models.

- [Runnable examples](../examples/README.md)
- [User documentation (LaTeX source)](user_guide.tex)

## Build

Requires CMake, a C++17 compiler and Eigen (on macOS: `brew install eigen`).

```bash
cmake -S . -B build
cmake --build build --target example_hh_trajectory
```

For your own CMake project, link `tiltedsbi::tiltedsbi`; see the user guide for a minimal setup.

## Main ABC headers

All names below are in the `abc` namespace. See the [examples](../examples/README.md) for usage and the [user guide](user_guide.tex) for details.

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

`sim/symbolic/casr_analysis.hpp` uses SymbolicC++ to identify conditionally affine drift/variance from symbolic propensities and stoichiometry, then generate numerical C++ model headers. SymbolicC++ is an optional build-time dependency; generated solvers do not use symbols. The four-model example identifies LV and repressilator CASR coordinates, flags NF-κB's clipped `Kn` equation, and separates HH's voltage ODE from its three stochastic gates. See [the generator example](../examples/symbolic/README.md) for setup, assumptions and tests.

## Parameters and priors

`abc::ParamConfig` specifies the fixed parameters, the parameters to infer, and their priors. Parameter vectors use `Eigen::VectorXd`. Currently, only independent uniform priors are supported. See the user documentation for setup examples.

## Gaussian proposal kernel

`abc::MVNKernel` (`abc/mvn_kernel.hpp`) provides multivariate Gaussian sampling and log-density evaluation. `GaussianMixtureProposal` samples previous particles and evaluates their Gaussian-mixture density. `from_particles` builds the kernel from twice the weighted covariance of particles with normalized weights. It stores the Cholesky factor for reuse and adds small diagonal jitter if factorization fails. Matrix operations use Eigen.

## Summary whitening

`abc/summary_whitening.hpp` fits a summary mean and sample covariance using Eigen, then whitens simulated and observed summaries. `abc/summary_io.hpp` loads trajectories and the network, fits whitening, and saves or loads the result. Preprocessing must match network training. See the user guide for the short example.

## Tilting-scale calibration

`abc/tau_calibration.hpp` selects nearby prior-predictive parameters, simulates fresh trajectories through callbacks, caches summary distances, and selects the tilting scale using a median ESS constraint. It reuses the inference tilt weights and existing whitening code. The returned `tau_squared` is τ²; calibration CSV readers/writers live in `summary_io.hpp`.

## ABC-SMC

Forward and tilted inference share one worker loop in `abc/abc_smc.hpp`. `ABCSMCConfig` sets the particle count, rounds, threads, simulations per parameter and quantile. `forward_abc_smc` and `tilted_abc_smc` accept the same arguments and return `InferenceResult`. Each supports calibrated summaries or custom summary/distance callbacks. The calibrated `tau_squared` stays fixed. Calibration can use P=50 while inference uses P=1.

Each worker fills its accepted-particle quota one proposal at a time. Counts include rejected proposals; out-of-support proposals require no simulation. Both methods use `ABCSMCConfig`; the shared engine and pipeline adapters are internal (`abc::detail`). See the user guide for details.

## Inference output

`abc/inference_output.hpp` saves particles and diagnostics after each completed round, plus a CSV summary across rounds. Thresholds, proposal counts and simulation counts have explicit field names. Simulation counts cover inference only; they exclude prior-predictive generation and calibration.

This running draft will gain brief installation and quick-start instructions as the corresponding code is reviewed.

## Editable LV workflow

The [LV examples](../examples/lotka_volterra/README.md) separate trajectory
simulation/plotting, prior-predictive generation, Python network training and
C++ inference. Configuration is in the source files. Experiment drivers live in
`experiments/`; supporting Python scripts are grouped under `scripts/training/`,
`scripts/plotting/`, `scripts/calibration/` and `scripts/cluster/`.
