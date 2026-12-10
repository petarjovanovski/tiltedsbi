# Release core code review

Initial review: 1 December 2026 against the local release working tree. The file-by-file ledger below records subsequent work. Line numbers are updated for completed files; other entries describe the initial snapshot.

## GitHub cleanup branch verification — 10 December 2026

Prepared release/core-cleanup-and-examples from the reviewed local changes, merged current origin/main and retained the updated README despite the remote deletion. Preserved the upstream build workflow and added Eigen installation for Linux/macOS and Torch jobs. Excluded local editor settings, the root-level Milstein copy and deferred modifications to include/sim/milstein_lv.hpp. A clean git-archive snapshot builds all non-Torch targets and passes all ten default tests. The earlier optional-symbolic build passes eleven tests. Torch and Python training remain pending external verification. Existing examples PR #1 remains open; this cleanup includes that work and will be submitted as a separate reviewable PR, without merging main.

## Release layout and LV workflow — 10 December 2026

Moved executable drivers from src/ to experiments/ and standardized model folder names to lotka_volterra, hodgkin_huxley, repressilator and nfkb in experiments/examples. Moved experiment-only exp/common.hpp to experiments/helpers.hpp. CMake supplies the private experiment include path. Core remains header-only in include/; no numerical algorithms changed. Renamed tau_cached_calibration.hpp to tau_calibration.hpp, the Gaussian calibration driver sources/targets to *_fit_whitening, and lv_calibrate_tau_cached to lv_calibrate_tau. Updated includes, source paths, executable references, cluster launchers and documentation; the corresponding Repressilator whitening launcher was renamed too.

Organized Python scripts under scripts/training/, scripts/plotting/ and scripts/calibration/; cluster launchers remain scripts/cluster/. Updated script references and plotting root detection. Existing model inference examples still use experiment common wrappers; relocating reusable wrappers into the public API remains a separate decision.

LV trajectory.cpp now includes public simulator headers directly. Added prior_predictive.cpp with editable prior/settings and native binary training-pair export, train_summary.py configuring the existing Python trainer, and optional learned_inference.cpp with TorchScript summaries and whitening fitted from the same training sample. Kept the small no-Torch inference.cpp demonstration. README and LV example guide show the sequence. Demonstration defaults are 1,000 training paths and 20 training epochs, not scientific experiment settings.

Verification: reconfigured and rebuilt all optional-symbolic non-Torch targets; eleven CTests pass. LV smoke run in /private/tmp/casr-layout-smoke generated a trajectory, 1,000 finite training paths with shape (1000,2,51), parameters in the configured prior, and four forward inference rounds. Both Python plots were generated using the Agg backend; trajectory inspected. All 26 Python files parse and all 47 shell/Slurm scripts pass bash -n. PyTorch/Lightning and libtorch are unavailable locally: training and learned_inference.cpp execution/compilation remain unverified. No cluster jobs launched and no GitHub changes published.

## DONE: NF-kB model naming review — 10 December 2026

Clarified state/parameter/component/reaction names, local nonnegative-component accessors, time steps, increments, propensity arrays, initial state and drift-cache exponential/forcing factors in sim/models/nfkb.hpp. Retained species names, kinetic rates and biological Hill exponent h. Updated the paired-pipeline test for the renamed cache.model_parameters field. Preserved all formulas, historical initial-state convention, rate scaling, piecewise Kn handling and drift sweep order; no propensity consolidation was attempted.

Temporary comparisons against the pre-change header cover 1,000 seeded states/parameter sets: exact initial states, all 25 bulk and individual propensities, all 12 drift coefficients, cached factors, full symmetric drift sweeps and EM updates. Kn flow checked at three step sizes with states below/above its switching threshold and with negative switching limits. Bulk and individual propensity paths also agree to floating-point tolerance. Full optional-symbolic non-Torch build and all eleven tests pass. Torch execution remains unverified locally.

## DONE: Repressilator model naming review — 10 December 2026

Clarified state, parameters, component/gene indices, repressor and mRNA indices, step size, Brownian increments, transcription rates, reaction indices, propensities and normalization in sim/models/repressilator.hpp. Hill-function h is now powered_ratio, distinct from step_size. Mathematical coefficient and biological parameter names, comments, public function names, formulas and operation order retained. Temporary pre/post comparisons give exactly equal Hill values, CASR coefficients, aggregated increments and EM updates across 1,000 seeded inputs. Full optional-symbolic non-Torch build and all eleven tests pass.

## Hodgkin–Huxley naming and shared reflection — 10 December 2026

Clarified generic state, parameter, step/increment, conductance, gate-rate, noise and summary variable names in sim/models/hodgkin_huxley.hpp, retaining biological symbols and mathematical coefficients. Removed duplicate reflect01 and reused ReflectUnitInterval::apply for EuM/Milstein gates; Lamperti gates already use that policy. Removed unused HHVoltageSummaryConfig::dt and its assignments/read in callers. Retained sampling-interval metadata with its original estimated-observation-interval fallback, independent of summary configuration.

Temporary pre/post checks cover 1,000 random states through all four full-system methods (agreement within 1e-12 relative/absolute tolerance), 10,000 large reflection inputs and exactly equal seven-coordinate summaries. Shared reflection has a different floating-point operation path, so bitwise equivalence is not claimed. Full optional-symbolic non-Torch build and all eleven tests pass. Torch-only callers were updated but not compiled locally. Existing negative-delta Lamperti and zero-delta symmetric-fallback review points remain unchanged.

## DONE: Lotka–Volterra model naming review — 10 December 2026

Renamed component/state/parameter/step-size/Brownian-increment variables and gave rates, propensities, noise amplitudes and aggregation intensities descriptive names in sim/models/lotka_volterra.hpp. Public function names, comments, formulas, evaluation order and boundary handling retained. A temporary pre/post comparison gives exactly equal CASR coefficients, aggregated increments and EM updates for 1,000 seeded random inputs. Full optional-symbolic non-Torch build and all eleven tests pass.

## CASR scalar-stepper variable names — 10 December 2026

Renamed state, transformed state, step size, Brownian increment, half-step size, squared delta, exponential factor and squared transformed-state locals in casr_steppers.hpp; mathematical coefficient names and comments retained. Verified token-level equivalence after identifier substitution. Full optional-symbolic non-Torch build and all eleven tests pass. Retained zero-delta fallback and sign handling: active HH gate callers use delta=(beta-alpha)/N, so a positive-delta precondition cannot be imposed on this shared header. No numerical corrections were made in this naming change; negative-delta inverse and additive-case symmetric splitting remain separate review points.

## CASR boundary-policy naming — 10 December 2026

Renamed the template parameter BC to BoundaryPolicy throughout casr_steppers.hpp. Removed the unused OdeSde::apply_bc wrapper from splitting.hpp; boundary handling remains inside the scalar steppers. No numerical formulas changed. Full optional-symbolic non-Torch build and all eleven tests pass.

## Ordered fold execution for coordinate schedules — 10 December 2026

Replaced the empty/base and recursive execute_schedule overloads with one generic-lambda/comma-fold implementation. Retained BlockList, all public schedule/block interfaces, execute_block, coordinate formulas and increment selection. The obsolete base/recursive labels were replaced with comments describing ordered execution and half/full noise selection; other comments remain. Half-block index advances only for half-blocks. No schedule-validation or numerical-policy changes were introduced.

A temporary comparison with the pre-change recursive header reproduces LV and repressilator states exactly for 100 seeded steps, and confirms empty-list execution is a no-op. Full optional-symbolic non-Torch build and all eleven tests pass; the guide compiles. The supported two-half-block convention remains unchanged.

## Coordinate splitting variable names — 10 December 2026

Applied descriptive boundary-policy, state, parameter, step-size, component/channel, increment and half-block-index names in splitting.hpp. Kept public schedule/block names, recursive execution, increment selection and all comments. No fold-expression refactor or schedule-validation change was made. An inverse-renaming check reproduced the original text before formatting. Full optional-symbolic non-Torch build and all eleven tests pass, including seeded generated-vs-handwritten Lamperti paths. Naming review is complete; recursive scheduling and its two-half-block convention remain for further discussion.

## Optional SymbolicC++ CASR analysis and generation — 9 December 2026

Added sim/symbolic/casr_analysis.hpp. analyze_reactions accepts independent state symbols, symbolic propensities and nu[species][reaction], assembling drift and diagonal variance. analyze_equations handles directly supplied SDEs. Zero second derivatives plus residual checks establish conditional affinity; unresolved/nonlinear/piecewise expressions are reported for separate treatment, and zero variance is classified as a deterministic affine ODE. Domains, positivity and boundary policies are explicit assumptions, not inferred proofs.

The writers emit component_params and optional CLE propensities/aggregate_dB/em_step using only numerical C++. AST-based emission supports sums, products, powers and explicit bindings; missing bindings fail instead of textual rewriting. Opaque rates declare state dependencies and map to stable numerical implementations. Used bindings are cached once per coordinate. Noise aggregation retains shared reaction channels; emitted EM updates compute all propensities/amplitudes before updating states. Coefficient templates also permit compile-time coordinate selection. Existing handwritten production models were not replaced.

examples/symbolic/generate_models.cpp supplies LV, repressilator, full 25-channel NF-kB and direct-equation HH fixtures. Results: LV 2/2; repressilator 6/6; NF-kB 11/12, with index 7 Kn requiring piecewise treatment; HH indices 1/2/3 CASR, voltage index 0 an affine ODE. Both Kn branches are independently checked but no automatic crossing algorithm is invented: retain the existing NFkB NDN piecewise drift flow. Generated component_params for Kn throws; its generated EM propensities include the clip. HH output is a coefficient adapter, not an invented chemical-reaction model.

BUILD_SYMBOLIC_MODELS defaults OFF. When enabled, SYMBOLICCXX_INCLUDE_DIR points to upstream SymbolicC++ headers and CMake builds a generator, four numerical headers/report, and test_generated_models. SymbolicC++ 3.35 was downloaded from the upstream SourceForge archive into /private/tmp/casr-symbolic-dependency; it is not vendored. Its dependency is limited to the single generator translation unit; the generated numerical test compiles without its include directory. Documentation describes this optional GPL-licensed upstream tool and the generated numerical-code separation.

Verification: optional full non-Torch build and all eleven CTest tests pass; default build without symbolic support also passes, and the guide compiles. Tests compare all coefficients with handwritten models/assembled CLE moments over 100 random physical-domain state/parameter configurations, both IKK branches and HH limiting voltages; check reaction-noise covariance, safe refusal of Kn, nonlinear/variance-only/catalyst/cancellation classification, and seeded LV EM/Lamperti paths. A local coefficient-only timing probe found LV comparable and repressilator faster, but HH about twice as slow as handwritten coefficients even after caching bindings. This is not a full solver benchmark or a guarantee of equal runtime; the generated path is optional and existing production solvers retain their performance. No symbolic operations occur in generated numerics. Torch execution remains outside local verification.

## Optional LV Milstein header restored — 9 December 2026

At the user's request, restored release/include/sim/milstein_lv.hpp from the original project include/sim/milstein_lv.hpp, resolving the optional abc_experiment build dependency. The restored header is copied from that source, not a reconstruction. Full non-Torch build passes again. The optional Milstein algorithm has not been newly numerically validated in this restoration.

## General solver variable names — 9 December 2026

Applied the approved descriptive names in solvers.hpp for parameters, initial state, observation spacing, steps per observation interval, component/noise counts, trajectory storage, step size, increments and loop indices. Kept solve/solve_full/solve_halves and time-setting helpers, existing casts, numerical operations and RNG ordering unchanged. An inverse-renaming check reproduced the original text before formatting. All ten test targets rebuild and pass. The full build is blocked separately because experiments/lotka_volterra/inference/abc_experiment.cpp includes sim/milstein_lv.hpp, which is currently absent; no unrelated restoration or driver changes were made.

## Shared observation model — 8 December 2026

Added sim/observation.hpp with observe_trajectory(trajectory, number_of_components, observed_components, measurement_sd, seed). Component-major input/output; requested component ordering; independent additive Gaussian noise drawn in time-then-component order; zero SD performs selection only. Validates dimensions, component bounds and finite nonnegative SD. Does not clip measurement noise.

Replaced lv_observation.hpp with direct generic calls retaining LV seed mixing. Repressilator protein/noisy-data helpers and NF-kB first-eleven selection delegate to the generic function. Their short model-specific wrappers retain readable observation definitions and seed policies. Existing caller noise levels remain unchanged, including the existing noise-free repressilator calibration/inference callers; this consolidation does not resolve or change historical observation-model choices. Updated the learned LV example and documentation.

Added the observation CTest: selection and ordering, input immutability, exact former LV/repressilator noisy-loop outputs across two seeds and three SDs, seeded repeatability and invalid inputs. Verification: full non-Torch build and all ten CTest tests pass; the LaTeX guide compiles. Torch execution remains unverified locally.

## Brownian noise names — 8 December 2026

Renamed OnlineNoise/FixedNoise to BrownianNoise/StoredBrownianNoise, set_h to set_step_size, and set_block_half to set_coarsening_factor. Clarified channel counts, generators, SDs, fine increments, coarsening and path-position names. Updated active callers. Kept next_full, next_halves and generate_base_half_increments names. Stored set_step_size remains deliberately a no-op, documented alongside the full-step relation h=2*k*fine_dt. README, running draft and guide describe fresh generation versus stored/coarsened noise.

Pre/post checks reproduce fresh and generated fine increments exactly for two seeds, multiple step sizes, and stored coarsening factors 1/2/4, including resets and full/half requests. An independent sum check verifies the coarse increments equal sums of the corresponding fine increments. No RNG order or numerical formulas changed. Verification: full non-Torch build and all nine tests pass; the LaTeX guide compiles. Torch execution remains unverified locally.

## Noise--drift--noise names — 8 December 2026

Renamed kick_drift_kick.hpp to noise_drift_noise.hpp. Generic helpers are affine_drift_flow, forward_drift_sweep, reverse_drift_sweep, symmetric_drift_step, joint_noise_step and noise_drift_noise_step. Local state/step/parameter/increment names were clarified. Updated includes and C++ model wrappers/callers to simulate_noise_drift_noise. Historical CLI/string labels remain kickdriftkick for existing scripts/paths. Numerical operations, noise increments and sweep order are unchanged; NF-kB retains its special cached drift implementation. A pre/post LV comparison gives exact state equality for 100 NDN steps with each of two seeded increment sequences. Full non-Torch build and nine tests pass; the guide compiles. This is naming cleanup, not a change to the scheme.

## HH solver cleanup — 8 December 2026

Renamed HHPath.t/traj to times/trajectory, and clarified time-grid, state, parameter, Brownian-increment and stepping-function names. Updated HH inference/data drivers, trajectory writers and examples. Kept std::vector storage, component-major layout, time-grid construction, method wrappers and numerical operations. A temporary pre/post comparison checks exact equality of times and every trajectory entry for EM, Lamperti Strang, Lie--Trotter and Milstein, two seeds and both regular/short-final-step grids. Full non-Torch build and nine tests pass. No numerical-method or storage redesign was performed.

## CASR stepper names — 8 December 2026

Applied the approved function names sqrt_nonnegative, to_lamperti, from_lamperti, lamperti_boundary and lamperti_drift_flow, plus clearer local names for step size, absolute delta, diffusion scale, noise direction, transformed boundary and proposed state. Mathematical coefficient and coordinate names, compositions and all comments were retained. An inverse-renaming check reproduced the pre-change header byte for byte, verifying that formulas and control flow are unchanged. Full non-Torch build and nine tests pass; the guide compiles. This completes the naming changes, not a new numerical-method validation or extraction of shared stepper blocks.

## Boundary policy names — 8 December 2026 (reviewed)

Applied the approved names ProjectNonnegative, AbsorbAtZero and ReflectUnitInterval. Policy members are absorbing_at_zero, absorb_at_transformed_boundary, apply and reached_transformed_boundary; the reflection helper is reflect and its transformed-boundary argument is transformed_boundary. Updated all active C++ callers and example/documentation references. Kept x/z coordinate names, all formulas and comments. The separate HodgkinHuxley::reflect01 implementation and scalar z_min helper are unchanged. Full non-Torch build and nine tests pass; the LaTeX guide compiles. Torch execution remains unverified locally.

## Consistent public inference API — 8 December 2026

The only public sampler names are now forward_abc_smc and tilted_abc_smc. Each has matching calibrated-summary and custom summary/distance overloads, uses ABCSMCConfig, and returns InferenceResult. The shared engine and pipeline adapters moved to abc::detail. Removed the old positional forward signature, compact ABCSMCResult and callback type. Updated model drivers, examples, tests and documentation; retained the user's comments in the shared worker implementation. InferenceResult now records the configured quantile and completed-round total_simulations, avoiding rebuilding parallel result arrays.

Both public methods select their respective proposal and tolerance rules. Custom-distance tilted inference now uses the configured tau_squared. Both return proposal-cap/incomplete-work information consistently instead of the former forward-only exception. Output callbacks receive RoundResult for either method. Existing checkpoint formats remain unchanged. Tests exercise matching custom/calibrated public interfaces with exact seeded agreement of particles, weights, thresholds and counts. Verification: full non-Torch build and all nine tests pass; the LaTeX guide compiles. Matching public overloads agree exactly on the seeded fixture. All existing shared-engine comment lines were checked against the pre-change snapshot and preserved. Torch compilation/execution remains unverified locally.

## Remove weighted summary quantiles — 8 December 2026

Removed the posterior-weighted median summary ESS/free energy fields, their computations, and corresponding round CSV/JSON outputs. Individual per-parameter diagnostics remain because free energies drive tilted proposals. Removed weighted_median/weighted_quantile from statistics.hpp. Initial calibration now calls util::quantile directly for its ordinary quantiles/medians; initial calibration diagnostics are retained. The unused P argument was removed from round-summary writers and their callers. Python posterior plotting quantiles and frozen historical reference code are outside this change.

This intentionally changes even-sized calibration medians from the historical lower order statistic to the interpolated median (average of two middle values). Recalibrating tau can therefore change its value; loading existing calibration files does not. Tests cover even-sized calibration quantiles/root bracketing and removal/formatting of output columns. Verification: full non-Torch build and all nine CTest tests pass; the LaTeX guide compiles. The frozen tau reference now owns its historical quantile helpers rather than importing deleted production helpers, preserving historical comparisons. Torch execution remains unverified locally.

## README header overview — 8 December 2026

Added a short main-types/functions table to the GitHub README and running README draft. Describes SummaryWhitening, fitting, single-vector and row-wise whitening, and squared distances; includes the other reviewed ABC headers. Updated obsolete function names in the adjacent paper-to-code table. Documentation-only change; no numerical code changed.

## Shared ABC-SMC engine — 7 December 2026 (implemented; ready for review)

User approved a common quantile rule, ordinary versus tilted distance statistics, removal of online recalibration, and a shared simple worker engine. No new public headers were added. `abc_smc.hpp` is now 581 lines versus 1050 immediately before this step.

- `run_abc_smc` owns all rounds, worker quotas, support rejection, importance weighting, normalization, diagnostics and stopping. `abc_smc` adapts the learned-summary pipeline; `tilted_abc_smc` selects tilted ancestor weights and tolerance statistics. The existing `forward_abc_smc` signature is retained as a thin adapter with its compact result format.
- `mvn_kernel.hpp`: `GaussianMixtureProposal` samples an ancestor through cumulative probabilities, samples the Gaussian, and evaluates the mixture log density. Its covariance is fitted once per round from the ancestor-weighted population, preserving the old guided covariance choice. Support rejection stays in the engine and counts every draw.
- `statistics.hpp`: one log-weight normalization, particle ESS and Eigen posterior-moments implementation. Proposal covariance retains its factor of two; posterior variance has no such factor.
- `evaluate_squared_distances` reuses `evaluate_abc` and `compute_tilted_weights`. Likelihood remains the unweighted passing fraction. Nonfinite distances fail. Both methods now use the same interpolated quantile of per-parameter mean accepted squared distances (tilt-weighted when selected), followed by sqrt and a positive floor. Removed the old guided lower-median convention and 0.9 shrink fallback. Consequently the original single-path forward adapter now records RMS accepted distance rather than mean accepted distance for P>1. This is intentional unification, not a claim of identical historical tolerance sequences.
- Removed the second sampler loop, batched proposals/trajectories, draw_proposals/mixture_log_q, duplicate rejection/diagnostic calculations, duplicate weight/ESS/moment loops, formatting helper and online recalibration hooks. Archived the previous sampler/tests and adaptive repressilator driver under `old/abc_smc_before_shared_engine_2026-12-07/`. The calibrated tau is fixed; calibration P=50 and inference P=1 remain independent.
- Renamed remaining bank C++ types and config fields (`ABCSMCConfig`, `ParticleDiagnostics`, `RoundResult`, `RoundSummary`, `InferenceResult`). Updated callers. Existing CSV/JSON plotting columns remain compatible. Removed the obsolete HH eval-batch option and updated its launcher. Learned summaries are serialized at the adapter boundary, preserving the former callback contract; SDE simulation runs concurrently. Workers store only P paths each.
- Counts are uint64_t. Out-of-prior proposals count but do not simulate. Incomplete rounds record actual simulator calls separately; NF-kB's attempted-total calculation uses that value instead of proposal count times P. Per-worker cap is quota times max_attempts_per_particle; common config zero means unlimited. Incomplete rounds are discarded; the older forward adapter retains its exception-on-cap behavior.

Verification: full non-Torch build and all nine CTest tests pass. Tests cover both public entry points, P=1/P=5, uneven worker quotas, exact simulator-call accounting, normalization, importance-weight formulas, fixed-thread seeded repeatability, invalid paths, exceptions, caps, common interpolated quantiles and preserved output columns. Equal free energies reduce guided proposals to forward proposals numerically. A Gaussian toy with an analytically computable ABC likelihood checks posterior mean/variance for both methods and P=1/P=5. A temporary comparison against archived helpers matches likelihood, accepted squared distance, tilt statistics, posterior moments, ancestor probabilities and mixture log densities within 1e-12. Existing Eigen and calibration reference tests pass. The LaTeX guide compiles. Full paper experiments were not rerun; Torch compilation/execution remains unavailable locally. Historical multi-round seeded populations/counts are not expected to match after batching removal and quantile unification.

## Forward likelihood weights — 7 December 2026

Removed the initial infinite-threshold overrides: all proposals now require a positive evaluated likelihood, initialize their weight from that likelihood, and record it unchanged. Later rounds apply the prior/proposal ratio directly; removed the thin abc_importance_weight helper. Nonpositive/nonfinite proposal densities raise an error. evaluate_abc explicitly excludes all nonfinite distances (including negative infinity); its existing strict threshold comparison is unchanged. Added an infinite-threshold regression with invalid trajectories and unequal likelihood weights, plus nonfinite-distance coverage. Full non-Torch build and nine tests pass; Torch execution remains unavailable locally.

## Forward worker loops — 7 December 2026

The approved forward-only replacement is implemented. Each worker fills a fixed accepted-particle quota (remainders distributed across workers), proposing one parameter and simulating exactly P trajectories before evaluating it. Removed batch proposal/seed/evaluation arrays, stored batch trajectories, atomic batch scheduling, and the separate batch acceptance loop. Round zero and later rounds share the worker loop. Previous particles and the proposal kernel are read-only; outputs use disjoint index ranges. Normalize weights, record diagnostics, call the round callback and check stopping only after workers join. Removed verbose per-particle initial-round output; completed-round diagnostics remain.

Each worker retains a generator seeded with seed + worker index across rounds. Results repeat at a fixed seed and thread count; thread-count changes and elimination of surplus draws can change later seeded populations. Simulation/summary/distance callbacks must support concurrent calls. The round-end callback remains on the calling thread. Each worker's proposal cap is its quota times max_attempts_per_particle; proposals outside the prior count toward that cap but require no simulations. Worker exceptions propagate after joining. Simulation counts include all completed trajectories from rejected proposals, with no surplus batch work. Existing int result-counter widths remain unchanged.

Checks: all nine non-Torch tests pass. Added forward tests for uneven quotas, excess requested threads, P=1/P=3, seeded repeatability, exact simulator-call accounting, importance-weight formulas, infinite/finite initialization, exceptions and exhausted caps. A temporary comparison with the pre-change function reproduced the initial serial population, likelihoods, distances and weights exactly for P=1/P=3 and finite/infinite thresholds. The guided engine below the tolerance-rule declaration is unchanged. LibTorch execution remains unverified locally.

## Forward sampler arguments — 7 December 2026

Renamed the entry point to `forward_abc_smc` and its arguments to descriptive names, including `simulations_per_parameter`, `number_of_threads`, and `initial_threshold`. Initialization samples only from the prior; uniform-box initialization and its driver/launcher options were archived under `old/uniform_box_initialization_2026-12-07/`. The initial threshold defaults to infinity. A caller may instead supply the median prior-predictive distance; finite thresholds apply rejection in round zero. The sampler does not compute that external median itself.

Verification: non-Torch build and nine CTest tests pass, including finite initial thresholds with P=1 and P=3 and the default infinite threshold. LibTorch compilation remains unverified locally. Worker-local accept/reject loops and attempt-limit semantics remain pending review; this change does not fix batching.

## File by file completion ledger

Read this ledger and the relevant dependency notes before changing a file. Work on one bounded responsibility at a time; a header's callers still need to be checked and tested.

After each agreed completion, update the [LaTeX user documentation](user_guide.tex) with concise usage instructions and the [running README draft](README_draft.md) only where needed for getting started. Keep detailed review status and verification evidence here.

**DONE means reviewed, necessary changes completed, and the recorded checks passed. Do not edit a DONE file as incidental cleanup while working elsewhere.** Reopen it only for a demonstrated bug or an agreed interface/dependency change; record the reason, add or update the regression check, and run its checks again. DONE is not a claim that all package-level issues are fixed.

| ABC header | Status | Scope and evidence |
| --- | --- | --- |
| `mvn_kernel.hpp` | **IN PROGRESS** — 6 December 2026 | Eigen now handles weighted vector/matrix operations, Cholesky, triangular solves and sampling transforms. Public interface, factor-two covariance and jitter retries retained. Frozen pre-Eigen implementation under tests/reference supports compatibility checks for dimensions 1–8 (covariance, density and seeded samples, absolute tolerance 1e-11; identical RNG state). Review remains open. |
| `param_config.hpp` | **DONE** — 6 December 2026 | Reviewed together; reopened with explicit user approval to use `Eigen::VectorXd` for full and inferred parameter vectors. Updated dependent inference, proposal, calibration-cache and example code. Mapping, priors and saved formats unchanged. Non-Torch build and all seven tests pass, including parameter mapping/sampling and cache CSV checks. Torch-enabled compilation remains unverified because local LibTorch is unavailable. |
| `logit_particle_cloud.hpp` | **REMOVED / ARCHIVED** — 6 December 2026 | User requested removal of optional particle-cloud initialization. Header and original integration files retained outside release under `old/logit_particle_cloud_2026-12-06/`. |
| `summary_whitening.hpp` | **IN PROGRESS** — 6 December 2026 | Reduced from 710 to 54 lines: Eigen-based fitting/whitening and summary distances. Removed custom matrix/table classes and handwritten linear algebra; separated IO/statistics/network processing. Eight non-Torch tests pass, including frozen-reference and file compatibility checks. Torch pipeline test added but unavailable locally. |
| `tau_calibration.hpp` | **IN PROGRESS** — 6 December 2026 | Model-agnostic selection/simulation/summary/cache/root workflow added. Shared tilt-weight mathematics with inference; one logsumexp in statistics. CSV functions moved into existing summary_io header, squared-scale names made explicit. Review remains open. |
| `abc_smc.hpp` | **IMPLEMENTED / READY FOR REVIEW** — 7 December 2026 | Shared worker engine, common quantile, Gaussian mixture proposal, fixed tau and no online recalibration; see the latest entry above. Nine non-Torch tests pass. |
| `neural_summary.hpp` | **IN PROGRESS (batch integration)** — 6 December 2026 | Approved readability renames and an input trajectory-length check before indexing. User-approved review complete: single-path evaluation unchanged. Reopened for the authorized whitening cleanup: moved batching/preprocessing here, with `TrajectoryBatch` and Eigen matrices. Torch-enabled compilation and execution remain unverified locally because LibTorch is unavailable; this status records review completion, not Torch validation. |
| `inference_output.hpp` | **DONE (review)** — 6 December 2026 | User agreed to move on with the current JSON/CSV identifiers and readable console labels. Renamed from `bank_output.hpp`; explicit threshold/proposal/simulation fields and median keys without “bank”. Guidance flag retained. Non-Torch build and seven tests passed; old/new output and reader comparisons passed. Torch-enabled driver compilation remains unverified locally. |

Neural-summary check: non-Torch rebuild and all seven tests passed after the renames and length guard. These checks do not compile or exercise the `USE_TORCH` implementation; Torch runtime validation remains outstanding.

Completion requires: a bounded scope, tests before the implementation change where applicable, the necessary fix/refactor, relevant caller/smoke checks, and an entry describing what was preserved and what remains elsewhere. A file can be completed without rewriting it if no implementation change is warranted.

### ABC-SMC bounded cleanup — 7 December 2026

`abc_importance_weight` review complete: renamed the former forward-bank helper and updated its caller/tests. Arguments, guard and weight formula unchanged. Rebuilt and passed `rejection_bank`. Potential consolidation with guided log-space weighting remains for that block's review.

`evaluate_abc` review complete: renamed from `evaluate_rejection_bank`; locals now use `threshold`, `distance`, `number_accepted`, `number_finite`, `accepted_distance_sum`, `finite_distance_sum` and `evaluation`. Updated active callers; casts and calculations unchanged. Rebuilt and passed `rejection_bank`, including its full forward-round/fixed-quantile check. Whole-header review remains open.

First-section review applied: result fields now use `likelihoods_by_round`, `thresholds_by_round`, scalar `quantile`, `round_wall_seconds`, `acceptance_rates_by_round`, and `particle_ess_by_round`. Named callback arguments document its round/particles/distances contract. `ABCEvaluation` replaces `RejectionBankEvaluation`, with `likelihood` and `distance`; the unused stored pass counter is removed (local counting remains).

The user explicitly requested one fixed quantile per forward run. Removed the optional quantile-switch code, CLI arguments and cluster-script plumbing; round CSVs report the fixed `result.quantile`. Some historical launchers did configure switching, contrary to the initial assumption that it was always fixed; pre-change sampler/driver/script snapshots are preserved outside release in `old/abc_quantile_switch_2026-12-07/`. Historical switched-quantile runs should use those snapshots. Added a three-round forward test checking every threshold uses the same quantile and the round callback fires for each completed round. Counter-width changes are deferred to the execution/accounting review. Prior-only initialization and worker-local execution changes remain pending, as this step covers the initial structs.

Compared the two engines before consolidation. The standalone forward engine starts from a prior round with infinite epsilon and uses its distance callback/quantile update. The guided engine uses finite initial rejection, squared whitened distances, fixed proposal batches and configurable tolerance updates. These are statistical/reproducibility differences, so the engines were not silently replaced by one another.

Removed the two fixed metadata strings from `ABCSMCResult`; existing driver output retains the same literal labels and columns. Guided rounds now cache one MVN covariance/Cholesky factor after selecting the round's proposal population, reusing it for proposal draws and mixture densities. Existing helpers accept the cached factor; their fallback interface remains usable for direct calls. Tests compare cached/uncached samples, density and RNG state, plus 12 before/after round outputs (all particles, weights and simulator counts match exactly).

LV and NF-kB default calibration folder names now use a separate fixed calibration count of 50; repressilator uses its existing calibration count of 50. Inference P no longer controls those folder names. Other calibration counts can still be selected via an explicit calibration path. Added a toy P=50 calibration followed by P=1 tilted inference test, checking that inference does not rerun calibration and uses one trajectory per evaluated parameter.

`initial_proposal_log_q` is not dead code: it evaluates the prior/uniform-box mixture for optional informed initialization. The user has been asked whether to remove that feature or retain it. No box-initialization behavior has been removed pending that answer. This is separate from the already archived saved-particle-cloud feature.

User decision (7 December): no informed/uniform-box starts; initialize from the prior, then use ABC proposals. Remove the associated initialization helpers/options during the function-by-function review; no further preference question is needed. User also requires worker-local propose/simulate/accept-reject loops rather than fixed N-proposal simulation batches. Treat this as an explicit intended algorithm-execution change: keep P trajectories per parameter, count actual evaluated proposals/simulations, and test termination/parallel accounting. Do not equate P=1 with one candidate per existing N-sized batch. These changes remain to be implemented after the initial structs/helpers are reviewed.

Non-Torch build and nine tests pass for the bounded cleanup. Torch-enabled driver compilation remains unverified locally. Full engine consolidation and the remaining function-by-function review are still open.

### ABC-SMC entry review — 6 December 2026

Renamed the sampler header to `abc_smc.hpp` and updated active includes and documentation. No sampler functions or algorithms renamed in this step. The two fixed result strings (`likelihood_estimator`, `tolerance_distance`) belong to the traditional forward engine and serve only output metadata; no runtime alternative assignment was found. They do not describe all configurable tolerance rules of the guided engine.

Rename verification: non-Torch build and all nine tests passed. Torch-enabled compilation remains unverified locally.

Calibration P and inference P are numerically independent: the neural example loads calibration separately and uses inference P=1. However, the LV, repressilator and NF-kB drivers construct default calibration paths from inference bank_size. With inference P=1 and P=50 calibration, an explicit `--calibration` path is currently required. This default-path coupling is recorded for the ongoing review; not changed yet. Corrected the example's misleading squared-initial-tolerance comment (h0 is epsilon, not epsilon-squared).

### Tau calibration names and diagnostic removal — 6 December 2026

Approved type names: `CalibrationParameter`, `ParameterTiltStats`, `CalibrationTiltSummary` and `TiltedWeights`; shared weight calculation is `compute_tilted_weights`. The numerical tau header no longer uses “bank” identifiers. Updated all active callers; frozen reference implementations retain original names. `read_tau_calibration_cache` replaces the old reader name.

Removed `rb_score` from the calibration record, cache builder and LV calibration calculation. Removed its column from newly written calibration-cache and per-parameter diagnostic CSVs. The cache reader accepts both new files and historical files containing the extra column (discarding it). ABC likelihood scores in the sampler and inference output are unchanged. Cache tests now check old/new reads yield identical distances rather than requiring identical CSV bytes across the intentional schema change.

Verification: non-Torch build and all nine tests passed, including original-solver numerical comparisons and new/legacy cache reading. LaTeX guide compiled. Torch-enabled driver compilation remains unverified locally; review remains open.

### Tau calibration cleanup — 6 December 2026

No additional public headers. `tau_calibration.hpp` now contains calibration records, shared tilt weights, ESS diagnostics, selection, distance caching, the bracketed solver and a callback-based workflow. CSV functions moved to `summary_io.hpp`; `logsumexp` has a single implementation in `statistics.hpp`, removing the previously ambiguous overloads. Both sampler diagnostics and calibration use `compute_tilted_weights`, with stable minimum-distance shifting. `CalibrationTiltSummary::tau` and numerical scale/bracket arguments are explicitly squared-scale names; historical CSV keys/units remain unchanged.

The `calibrate_tau` workflow selects nearest parameters, calls the simulator exactly P times per selected parameter, summarizes once through the supplied callback, whitens using the existing fitted transform, and solves from cached distances. Its convenience simulation loop is sequential. Existing model drivers retain their parallel and seed arrangements; NF-kB and repressilator reuse `cache_tau_distances`. LV's parallel per-parameter path and legacy metric handling are retained. Updated remaining Torch-only row-block uses to Eigen middleRows rather than recreating the removed helper.

Tests compare diagnostics and selected scales against a frozen original implementation; test mixed inclusion of sampler/calibration, single logsumexp, selection ties, unchanged cached CSV bytes, and exact simulator/summary callback counts. The default median ESS constraint, bracketing limits and 60 geometric bisections are preserved. Mathematical sharing can change last-bit rounding; equivalence is checked numerically. Torch-enabled driver compilation remains unavailable locally.

Verification completed: non-Torch build and all nine CTest checks pass. Selected tau-squared agrees with the frozen reference within 1e-11; diagnostic comparisons use floating-point tolerances. The callback workflow performs exactly selected_count × P simulator calls and one summary callback, with no simulation during root finding. Existing cache CSV serialization is byte-identical on the fixture. The LaTeX guide compiles. Review remains open for user inspection.

### Summary whitening simplification — 6 December 2026

The user authorized replacing the mixed calibration header with a model-agnostic whitening pipeline. Current responsibilities:

- `summary_whitening.hpp`: `SummaryWhitening` (Eigen mean and Cholesky factor), `fit_summary_whitening`, `whiten_rows`, `whiten_one`, squared Euclidean distances. Uses sample covariance with N-1 normalization and the existing ridge; optional diagonal fit preserves HH behavior. Reuses MVN's Cholesky helper, but not its weighted factor-two proposal covariance.
- `summary_io.hpp`: binary/metadata readers, calibration persistence and the optional file/network/fitting helper. Historical file layouts and non-identity distance metrics remain supported.
- `statistics.hpp`: existing quantile/median conventions and initial-threshold helper, unchanged mathematically.
- `neural_summary.hpp`: trajectory batch storage, preprocessing and single/batch network evaluation. The batch buffer is available without Torch. Single-path behavior is unchanged; Torch validation remains outstanding.

The initial dataset/calibration IO split and tiny pipeline/buffer headers were consolidated with user approval. Current public organization is three headers for whitening, IO/workflow and statistics, plus the existing network wrapper. Clearer IO locals include `file`, `shape`, `metadata`, `calibration`, `output_directory`, `matrix`, `match` and `result`; file keys and formats are unchanged.

Consolidation verification: rebuilt the non-Torch targets and passed all eight tests, including frozen-reference whitening and byte-for-byte legacy calibration compatibility. Updated all active includes and documentation; LaTeX guide compiles. Torch-enabled execution remains unverified locally.

Removed custom Matrix and ThetaTable, redundant LV metadata alias/loader, scalar covariance and solve/inversion/quadratic-form implementations, row-block copying, and the flat-vector Cholesky adapter. The LV-only observed CSV reader now lives in its sole model driver. Calibration drivers call the shared fitter rather than assembling mean/covariance/Cholesky themselves. No inference thresholds, tilting rules or simulator methods changed.

Verification: non-Torch build and all eight tests passed. New frozen-reference comparisons cover dimensions 1–8, full/diagonal fits, whitened values and distances; independent checks verify zero mean/unit sample covariance. Binary tests use non-square matrices and float parameter tables; old complete calibration files (including non-identity metrics) load and re-save byte-identically. A conditional Torch test exercises the file/network/fitting pipeline; it is not run locally because Torch is unavailable. Whitening review remains open.

### Summary-whitening rename and usage audit — 6 December 2026

Renamed `gaussian_calibration.hpp` to `summary_whitening.hpp` and updated includes/documentation; function bodies and output formats unchanged. Static search across release headers, drivers, examples and tests found callers for every free function, either externally or through helpers in this header. This is a source-usage audit, not a claim that every optional runtime branch is used in the paper.

Candidates for later agreed cleanup: unused `LVMetadata` type alias; trivial `load_lv_metadata` wrapper (two live callers); handwritten matrix/solve helpers replaceable by Eigen. IO, model-specific CSV reading and batch neural evaluation are used but belong elsewhere. No functions or aliases removed in this step.

Rename verification: non-Torch rebuild and all seven tests passed. Torch-enabled compilation remains unverified locally.

### Inference output labels — 6 December 2026

Renamed summary/output fields: `h` → `threshold`, `h_next` → `next_threshold`, `n_proposed` → `number_of_proposals`, `round_paths` → `round_simulations`, `cumulative_paths` → `cumulative_simulations`, `bank_median_r_p` → `median_normalized_ess`, and `bank_median_free_energy` → `median_free_energy`. Raw median-ESS storage is now `weighted_median_summary_ess`; normalization at output is unchanged. Driver final-summary fields follow the same terminology. Console labels explain ABC thresholds, parameter proposals, trajectory counts and posterior-weighted medians; the count note excludes prior-predictive generation and calibration and restricts totals to completed rounds. Integration-step fields elsewhere are unchanged.

`parameter_guidance_active` remains: it is false for forward runs and round zero and true for subsequent tilted rounds when enabled. Updated the three affected plot readers to accept new and historical count/proposal keys. The repressilator reader uses the explicit cumulative simulation count for new outputs and preserves its historical count reconstruction for old files. Existing result files were not edited.

Verification: non-Torch build and seven CTest checks pass. Separate executables against the pre-change and current headers generated 12 round CSV/JSON outputs with identical numerical fields after mapping keys and excluding wall time; particle CSVs are byte-identical. Verified the guidance flags and readable console labels. Exercised all three updated readers on old/new fixtures and checked Python syntax. The updated LaTeX guide compiles. Torch-enabled driver compilation remains unavailable locally.

### Particle-cloud initialization removal — 6 December 2026

Archived the header and pre-removal sampler, driver and script integrations in [old/logit_particle_cloud_2026-12-06](../../old/logit_particle_cloud_2026-12-06/README.md), outside release. Removed the optional cloud argument/config field, loading code and CLI flags from the samplers and four drivers. Updated cluster launch scripts; the cloud-only HH submission script is archived rather than shipped. Prior and uniform-box initialization remain. Saved historical run outputs were not changed. Other headers touched by this dependency removal are not thereby marked reviewed.

Verification: non-Torch build and all seven tests passed; modified cluster scripts pass `bash -n`. Torch-enabled drivers remain unverified locally because LibTorch is unavailable.

Before/after removal checks against the archived sampler matched all particles, weights and simulator counts exactly: 12 guided-engine rounds (forward/tilted, P=1/5), plus six traditional forward-engine rounds covering prior and fixed-epsilon uniform-box starts. Timing/progress text was excluded from numerical comparisons. No cloud-feature references remain in active release code or cluster scripts.

### Eigen parameter vectors — 6 December 2026

MVN follow-up: `cholesky_inplace(Eigen::MatrixXd&)` now infers the dimension; the flat-vector compatibility adapter lives with calibration's existing `Matrix` representation. The kernel tests exercise the matrix interface. Added `release/.clangd` pointing to the CMake compilation database in `release/build`; configure that directory to supply Eigen include paths to clangd.

Verification for the Cholesky interface change: non-Torch build and all seven tests passed, including original-kernel compatibility checks.

`from_particles` now reuses `cholesky_inplace` for the initial factorization and each jitter retry. Jitter values, covariance scaling and `log_pdf` are unchanged. Rebuilt all non-Torch targets and reran all seven tests successfully, including original-kernel comparisons and singular-covariance handling. MVN review remains open pending user completion.

Approved readability renames in `mvn_kernel.hpp`: `mu` → `mean`, `delta` → `difference`, covariance-local `matrix` → `covariance`, constructor-local `s` → `log_diagonal_sum`, `quad` → `squared_distance`, and sampling-local `z` → `standard_normal`. No function names or calculations changed. Rebuilt and passed the MVN kernel test, including frozen-baseline comparisons. Review remains open.

Further approved names: `L` → `cholesky_factor`, `R` → `dimension` throughout the kernel header, including constructor arguments. Updated direct factor accesses in tests; the frozen original implementation is unchanged. Rebuilt and passed `mvn_kernel`, `nfkb_paired_pipeline` and `inference_smoke`. Calculations unchanged; review remains open.

Full and inferred parameter vectors now use `Eigen::VectorXd`, including particle-cloud centers and cached calibration parameters. Removed the MVN vector conversion helper. Parameter indices, priors, trajectories, weights and summary lists retain their existing containers. Numerical models still receive `.data()` pointers; their integrators are unchanged. Other touched headers have only been updated for this interface change and are not marked reviewed.

Verification: all seven CTest checks pass. Separate executables built against the saved pre-change sources and current sources produced identical particle values, weights and trajectory counts for 12 completed smoke rounds (forward/tilted, P=1/5). The original pre-Eigen kernel comparison remains active for dimensions 1–8. The LaTeX guide and README draft use the new parameter types.

### CMake setup — 6 December 2026

MVN readability follow-up: covariance and `MVNKernel::L` now use `Eigen::MatrixXd`; parameter arguments remain `std::vector<double>`. One explicit copying helper replaces repeated `Eigen::Map` expressions. `cholesky_inplace` retains its flat-vector interface for calibration callers. Tests accessing the factor now use matrix indexing. The covariance helper and factor constructor now take/return Eigen matrices, so these internal interfaces differ from the original version; sampler calls and saved output formats are unchanged.

Added the header-only `tiltedsbi::tiltedsbi` target carrying the include path, C++17 requirement and Eigen dependency. Existing executables link this target through `casr_executable`. A minimal consuming project is documented in `user_guide.tex`. This prepares the build for Eigen; no MVN numerical implementation has changed.

Verification: non-Torch build and all six CTest checks passed. A separate minimal CMake project linked the target, used `ParamConfig` and Eigen Cholesky, and ran successfully. The updated LaTeX guide compiled successfully.

The reusable implementation is predominantly header-only: **23 headers under include**, plus **three model simulation headers currently under src**. All **23 C++ files under src define main** and are application drivers, not separately compiled library implementations. Some reusable IO and calibration work is still embedded in those drivers.

The numerical building blocks are already reasonably separated. The main work is to expose a small public interface, give model configuration explicit ownership, and separate statistical algorithms from IO. Removing templates from the internals is unnecessary; users should not need to write them.

## 1 Current structure

```mermaid
flowchart TD
    E["Applications and examples"] --> W["Model simulation wrappers"]
    W --> M["Biological models"]
    W --> S["Trajectory solvers"]
    S --> N["Brownian increments"]
    S --> T["Numerical steps and splitting schedules"]
    T --> M
    T --> B["Boundary policies"]
    E --> A["Forward or guided ABC SMC"]
    A --> P["Priors and Gaussian proposals"]
    A --> W
    A --> U["Summary statistics and distances"]
    U --> C["Whitening and tilting calibration"]
    A --> O["Result writers"]
```

A **model** supplies biological rates and coefficients. A **stepper** advances a state by one numerical step. A **solver** repeats steps and records observation times. An **observation model** selects channels and adds measurement noise. A **summary map** compresses observations. **ABC-SMC** proposes parameters, invokes the simulator, evaluates acceptance and computes importance weights. These responsibilities should remain distinct.

### Simulation core

| Header | Functions and types to read | Responsibility and placement |
| --- | --- | --- |
| [include/utilities.hpp:11](/Users/perojov/Projects/CASRProject/release/include/utilities.hpp:11) | `splitmix64` 11; `quantile` 18; `compute_n_intervals` 32 | Seed derivation, interpolated quantiles, validation that duration is divisible by observation spacing. Small shared support; could be named more specifically. |
| [include/sim/noise.hpp:10](/Users/perojov/Projects/CASRProject/release/include/sim/noise.hpp:10) | `OnlineNoise` 10, `set_h` 23, `next_full` 31, `next_halves` 38; `generate_base_half_increments` 46; `FixedNoise` 71, `set_block_half` 95, `next_halves` 105/107, `next_full` 129 | Online Brownian generation versus stored increments coarsened along the same Brownian path. Correct numerical layer. FixedNoise is especially relevant to coupled accuracy studies; ordinary users need not configure it. |
| [include/sim/boundary.hpp:9](/Users/perojov/Projects/CASRProject/release/include/sim/boundary.hpp:9) | `Project0` 9; `Absorb0` 18; `Reflect01Fast` 27; `apply_x` and `hit_z` on each | Projection, extinction stopping and gate reflection. Correct shared policy header. Projection and absorption can produce the same clipped X value but differ in transformed substeps; retain both. |
| [include/sim/casr_steppers.hpp:8](/Users/perojov/Projects/CASRProject/release/include/sim/casr_steppers.hpp:8) | `sqrt_pos` 8, `noise_sign` 10, `lamperti_to_alpha` 14; `x_to_z` 20, `z_min` 26, `z_to_x` 32; `casr_to_lamperti` 37; `drift_ode` 54; `step_ode_sde_ode` 66; `step_ode_sde` 138 | Scalar Lamperti maps, exact transformed drift subflow, noise substeps and boundary handling. The two step functions implement different compositions. Their additive-noise fallback advances deterministic affine drift and adds a Gaussian increment; it is not generally an exact OU transition. Correct low-level header. |
| [include/sim/splitting.hpp:7](/Users/perojov/Projects/CASRProject/release/include/sim/splitting.hpp:7) | `OdeSde` 7; `step_component` 18; `Block` 32, `HalfBlock` 38, `FullBlock` 39; `detail::execute_block` 46, `detail::execute_schedule` 72/78; `Schedule` 102; `substep_halves` 108; `substep_full` 119 | Composes frozen-coordinate updates and selects the corresponding full/half increments. Template machinery belongs here, behind predefined methods. A user should not have to write a schedule to use an existing model. |
| [include/sim/kick_drift_kick.hpp:9](/Users/perojov/Projects/CASRProject/release/include/sim/kick_drift_kick.hpp:9) | `exact_affine_drift` 9; `drift_sweep_forward_all` 19; `drift_sweep_reverse_all` 30; `drift_operator_strang_all` 41; `diffusion_kick_from_em` 48; `substep_kickdriftkick_all` 57 | Generic joint-noise/drift/joint-noise splitting. Requires the model's conditional coefficient interface. The zero-dt EM call is used as a noise-only update. Correct numerical layer, but NF-kB needs its specialized cached drift instead of blindly using this generic path. |
| [include/sim/solvers.hpp:28](/Users/perojov/Projects/CASRProject/release/include/sim/solvers.hpp:28) | `detail::HasSetTime` 13/16, `maybe_set_time` 19; `solve` 28; `solve_full` 75; `solve_halves` 84 | Repeats substeps on a regular observation grid, with integration step obs_dt/A, and returns species-major values. The last two functions are thin adapters selecting increment layout, not duplicate algorithms. Correct template header. |
| [include/sim/hh_solver.hpp:13](/Users/perojov/Projects/CASRProject/release/include/sim/hh_solver.hpp:13) | `HHPath` 13; `hh_time_grid` 18; `simulate_hh_path_on_grid` 49; `simulate_hh_em_path` 89, `simulate_hh_ls_path` 98, `simulate_hh_lt_path` 109, `simulate_hh_milstein_path` 120 | HH-specific trajectory facade and time-grid loop. Returns times as well as a component-major path. Allows a final shortened step, unlike the general solver's regular observation grid. Keep the convenient wrappers; consider sharing the stepping loop only after preserving these differences. |
| [include/sim/lv_observation.hpp:12](/Users/perojov/Projects/CASRProject/release/include/sim/lv_observation.hpp:12) | `observe_lv_full` 12 | Adds Gaussian observation noise with a separately derived seed. Belongs in an observation layer rather than numerical integration. Optional for noise-free simulation; important for matching the published LV observation model. |
| [include/sim/milstein_lv.hpp:13](/Users/perojov/Projects/CASRProject/release/include/sim/milstein_lv.hpp:13) | `trigamma_approx` 13; `iterated_integrals_wiktorsson_step` 29; `solve_lv_milstein_full` 136 | Specialized LV Milstein comparator including iterated-integral simulation. Needed for that benchmark, not for core splitting or ABC. Could live under an optional numerical-comparison area. Do not equate it with HH's scalar gate Milstein updates. |

### Biological models

| Header | Functions and types to read | Responsibility and placement |
| --- | --- | --- |
| [include/sim/models/lotka_volterra.hpp:7](/Users/perojov/Projects/CASRProject/release/include/sim/models/lotka_volterra.hpp:7) | `LotkaVolterra` 7; `component_params` 12; `aggregate_dB` 36; `em_step` 61 | Conditional CASR coefficients, aggregation of reaction-level increments, and LV Euler-Maruyama update. Biology and numerical EM update share one header. This is small enough to retain initially. Parameters are positional rather than named. |
| [include/sim/models/repressilator.hpp:7](/Users/perojov/Projects/CASRProject/release/include/sim/models/repressilator.hpp:7) | `Repressilator` 7; `hill` 12; `protein_index_for_mrna` 22; `component_params` 32; `gene_id_from_component` 57; `aggregate_dB` 65; `em_step` 100 | Repression law, gene indexing, conditional coefficients, reaction noise and EM update. Same basic contract as LV. Keeping biological functions here is appropriate. |
| [include/sim/models/hodgkin_huxley.hpp:12](/Users/perojov/Projects/CASRProject/release/include/sim/models/hodgkin_huxley.hpp:12) | `HodgkinHuxley::Params` 16; population accessors 30/34/38, `set_noise_levels` 43, `params_from_theta` 56; gate rates 69–97; `solve_voltage_exact` 102; `reflect01` 118; gate steps 126/138/151/173; `component_params` 190; full steps `em_step` 236, `milstein_step` 259, `casr_strang_step` 287, `casr_lt_step` 317; summary configuration 343, `hh_voltage_summary_from_voltage` 351, `hh_voltage_summary` 419 | Combines model rates, mutable population settings, numerical composition and statistical summaries. Rates and parameter defaults belong here. Gate/full-system steppers could move to a numerical adapter; voltage summaries should move to a summary header. See confirmed configuration issue below. |
| [include/sim/models/nfkb.hpp:17](/Users/perojov/Projects/CASRProject/release/include/sim/models/nfkb.hpp:17) | `NFkB::Params` 21, `params_from_theta` 56, `set_omega` 69, `get_omega` 73; `Nu` 76; `propensities` 104; `default_x0_counts` 164; `reaction_propensity` 188; `drift_component_params` 279; `NDNDriftCache` 365; `affine_flow_factors` 374; `make_ndn_drift_cache` 385; `kn_drift_flow` 412; `ndn_drift_update` 439; `ndn_drift_operator` 467; `em_step` 494; private `omega_ref` 518 | Stoichiometry and rates, initial-state convention, two propensity evaluation paths and an optimized model-specific NDN integrator. Biology belongs here; cached drift machinery is a candidate for an NF-kB numerical adapter. Preserve the piecewise Kn flow, rate scale and initial-state convention when moving it. Omega is process-global, not thread-local. |

There is **not yet one interchangeable model interface**: LV and Repressilator expose `aggregate_dB`; HH has a custom mixed deterministic/stochastic splitting; NF-kB has a custom drift cache and Kn flow. A public facade should dispatch to these existing implementations, rather than force all models through one numerical template.

### Inference and calibration

| Header | Functions and types to read | Responsibility and placement |
| --- | --- | --- |
| [include/abc/param_config.hpp:9](/Users/perojov/Projects/CASRProject/release/include/abc/param_config.hpp:9) | `UniformPrior` 9, `sample` 12, `contains` 16, `log_pdf` 17; `ParamConfig` 25, `sample_random` 30, `fill_full` 36, `in_support` 43, `log_prior` 51; `Particle` 59 | Uniform priors, inferred/fixed parameter mapping and weighted particles. Correct core responsibility. Named parameter configuration would make the public interface safer than parallel index/bound vectors. |
| [include/abc/mvn_kernel.hpp:13](/Users/perojov/Projects/CASRProject/release/include/abc/mvn_kernel.hpp:13) | `rm_idx` 10; `weighted_covariance` 13; `cholesky_inplace` 60; `MVNKernel` 87, `from_particles` 101, `log_pdf` 127, `mvn_sample` 148 | Gaussian perturbation kernel, twice weighted covariance, factorization with jitter, sampling and density. Core proposal machinery. General Cholesky could live in shared linear algebra; the proposal-specific covariance factor of two should remain explicit. |
| [include/abc/abc_smc.hpp:97](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:97) | `ABCSMCResult` 28; `RejectionBankEvaluation` 46; `evaluate_abc` 54; `abc_importance_weight` 87; `forward_abc_smc` 97 | General forward bank ABC-SMC. Accepts a single-path simulator, a single-path summary and a distance callback. Default round zero is the prior; later rounds reject according to the adaptive tolerance. Correct algorithm, oversized combined header. |
| [include/abc/abc_smc.hpp:641](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:641) | `BankThresholdRule` 634; `BankABCSMCConfig` 641; `BankParticleStats` 668; `BankRoundSummary` 680; `BankRoundResult` 698; `BankABCSMCResult` 704; `guided_abc_smc` 1098 | Separate engine supporting forward or tilted parameter proposals, batch neural summaries, diagnostic banks and optional recalibration callbacks. Core functionality, but it should be separated from the forward engine's types and from generic numerical utilities. See differences below before merging. |
| [include/abc/abc_smc.hpp:712](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:712) | `logsumexp` 712, `normalize_logweights` 721, `ess_from_particle_weights` 730; `weighted_mean_theta` 738, `weighted_sd_theta` 749 | Generic log-weight and particle statistics embedded in the sampler. Natural shared numerical/statistical helpers. |
| [include/abc/abc_smc.hpp:765](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:765) | `draw_proposals` 765; `mixture_log_q` 801; `draw_initial_proposals` 812; `initial_proposal_log_q` 831; `lookahead_ancestor_weights` 858 | Gaussian-mixture proposal construction and density evaluation, optional initial proposals, free-energy ancestor guidance. Good candidates for a proposal module reused by both engines. |
| [include/abc/abc_smc.hpp:923](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:923) | `threshold_distance2` 923; `choose_next_h` 944; `mean_of` 952; `TiltedWeights` 965; `compute_tilted_weights` 973; `rho_weighted_accepted_distance2` 1008; `add_tilting_diagnostics` 1027; `format_vector_brief` 1040; `row_block` 1057; `bank_forward_rejection` 1069 | Tolerance adaptation, finite-bank tilt statistics, accepted-bank likelihood evaluation, console formatting and matrix slicing. Move tilt mathematics into a common tilt module; formatting and row slicing do not belong in the sampler. |
| [include/abc/tau_calibration.hpp:18](/Users/perojov/Projects/CASRProject/release/include/abc/tau_calibration.hpp:18) | `CalibrationParameter` 18, `ParameterTiltStats` 24, `CalibrationTiltSummary` 32; CSV parsing/readers 40/50/99/157; `logsumexp` 200; `tau_stats` 212; `summarize_tau` 233; `find_tau_root` 260/287; CSV writers 294/312/346/374 | ESS-based tilt calibration using cached squared distances and a bracketed geometric bisection. The variable named tau in this implementation is tau squared; the overload comment at 285 explains it. Keep calibration logic, share tilt mathematics, move CSV helpers out. Optional when running forward ABC alone. |
| [include/abc/neural_summary.hpp:13](/Users/perojov/Projects/CASRProject/release/include/abc/neural_summary.hpp:13) | `NeuralSummary` 13; `load` 20; `operator()` 27 | Loads/evaluates a TorchScript network on one path. Optional Torch dependency. Batched evaluation is currently elsewhere; place both behind the same summary interface. Training is performed by Python scripts, not this C++ class. |
| [include/abc/inference_output.hpp:19](/Users/perojov/Projects/CASRProject/release/include/abc/inference_output.hpp:19) | `pad2` 19; `write_particles_csv` 25; `write_round_summary_json` 52; `write_round_summary_csv` 81; `write_round_files` 120 | Output for the guided engine's result types. This is correctly separated from algorithm mathematics. Forward results currently use other writers, so a common result/serialization interface is an eventual simplification. |
| [include/experiments/helpers.hpp:15](/Users/perojov/Projects/CASRProject/release/include/experiments/helpers.hpp:15) | `parse_int_list` 15; `ensure_parent_dir` 30; `euclidean_distance` 37 | Experiment CLI and filesystem helpers plus a generic distance. Not essential numerical core. Keep CLI helpers with applications; move Euclidean distance to shared summary/distance support. |

### Reusable wrappers currently under src

These are genuine reusable components, despite their location. They make the existing model pipelines simpler and should be promoted into the public simulation/observation layer before users are expected to import them.

| Header | Entry points | Recommended treatment |
| --- | --- | --- |
| [experiments/lotka_volterra/inference/lv_common.hpp:25](/Users/perojov/Projects/CASRProject/release/experiments/lotka_volterra/inference/lv_common.hpp:25) | `simulate_em` 25; `simulate_stranglt` 34; `simulate_ltlt` 48; `simulate_kickdriftkick` 61 | Public LV solver adapters. The schedule aliases at 18/20 specify the method variants; preserve them, including the ODE-SDE inner ordering. Move to a public model solver header. |
| [experiments/repressilator/inference/rep_common.hpp:27](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/rep_common.hpp:27) | `simulate_em` 27; `simulate_split` 36; `proteins` 50 | Promote simulation wrappers; put protein channel selection in the observation layer. Preserve the exact schedule at 20, projection and inner step ordering. |
| [experiments/nfkb/inference/nfkb_common.hpp:29](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_common.hpp:29) | `diffusion_kick` 29; `first_eleven_channels` 50; `simulate_kickdriftkick` 65; `simulate_em` 86; `read_full11_observed_csv` 97 | Split numerical wrappers, observation channel selection and CSV loading. Both simulation wrappers currently return observations rather than the full 12-state path; make this distinction explicit in a public API. |

## 2 C++ applications versus library implementations

Every source file below defines main. Keep the experiment programs for reproducibility; do not make biologists read them to use the package. Pure shared IO/calibration code can be extracted from them without deleting the drivers.

| Application | Entry | Purpose |
| --- | --- | --- |
| [hh/generate_hh_observed.cpp](/Users/perojov/Projects/CASRProject/release/experiments/hodgkin_huxley/generate_hh_observed.cpp:51) | `main`, line 51 | Generate an HH observed trajectory. |
| [hh/hh_prepare_summary_data.cpp](/Users/perojov/Projects/CASRProject/release/experiments/hodgkin_huxley/hh_prepare_summary_data.cpp:212) | `main`, line 212 | Prior-predictive HH parameters and seven voltage summaries. |
| [hh/hh_fit_whitening.cpp](/Users/perojov/Projects/CASRProject/release/experiments/hodgkin_huxley/hh_fit_whitening.cpp:90) | `main`, line 90 | Whitening, initial tolerance and files for HH inference. |
| [hh/hh_guided_abc_smc.cpp](/Users/perojov/Projects/CASRProject/release/experiments/hodgkin_huxley/hh_guided_abc_smc.cpp:106) | `main`, line 106 | HH inference driver using the bank engine. |
| [hh/hh_compare.cpp](/Users/perojov/Projects/CASRProject/release/experiments/hodgkin_huxley/hh_compare.cpp:197) | `main`, line 197 | Coupled numerical accuracy and timing comparisons. |
| [lv/inference/lv_prepare_data.cpp](/Users/perojov/Projects/CASRProject/release/experiments/lotka_volterra/inference/lv_prepare_data.cpp:105) | `main`, line 105 | LV observed and prior-predictive datasets. |
| [lv/inference/lv_fit_whitening.cpp](/Users/perojov/Projects/CASRProject/release/experiments/lotka_volterra/inference/lv_fit_whitening.cpp:47) | `main`, line 47 | Learned-summary whitening, initial tolerance and elite diagnostics. |
| [lv/inference/lv_calibrate_tau.cpp](/Users/perojov/Projects/CASRProject/release/experiments/lotka_volterra/inference/lv_calibrate_tau.cpp:40) | `main`, line 40 | Fresh/cached LV bank distances and tilt calibration. |
| [lv/inference/lv_guided_abc_smc.cpp](/Users/perojov/Projects/CASRProject/release/experiments/lotka_volterra/inference/lv_guided_abc_smc.cpp:39) | `main`, line 39 | Forward/tilted LV inference. |
| [lv/inference/abc_experiment.cpp](/Users/perojov/Projects/CASRProject/release/experiments/lotka_volterra/inference/abc_experiment.cpp:211) | `main`, line 211 | LV inferential accuracy with selectable integrators. |
| [repressilator/inference/repressilator_prepare_data.cpp](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/repressilator_prepare_data.cpp:102) | `main`, line 102 | General/full-state Repressilator data preparation. |
| [repressilator/inference/rep_prepare_data_K20.cpp](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/rep_prepare_data_K20.cpp:135) | `main`, line 135 | Protein-observation Repressilator data preparation. |
| [repressilator/inference/rep_fit_whitening.cpp](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/rep_fit_whitening.cpp:108) | `main`, line 108 | Learned-summary whitening and initial tolerance. |
| [repressilator/inference/rep_calibrate_tau.cpp](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/rep_calibrate_tau.cpp:39) | `main`, line 39 | Repressilator tilt calibration. |
| [repressilator/inference/rep_guided_abc_smc.cpp](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/rep_guided_abc_smc.cpp:57) | `main`, line 57 | Forward/tilted Repressilator inference and optional recalibration. |
| [repressilator/inference/repressilator_abc_experiment.cpp](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/repressilator_abc_experiment.cpp:208) | `main`, line 208 | Repressilator inferential accuracy. |
| [repressilator/inference/repressilator_summary_stability.cpp](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/repressilator_summary_stability.cpp:77) | `main`, line 77 | Discretization effects on learned summaries. |
| [nfkb/inference/nfkb_prepare_full11_data.cpp](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_prepare_full11_data.cpp:119) | `main`, line 119 | NF-kB observed and prior-predictive datasets. |
| [nfkb/inference/nfkb_fit_whitening.cpp](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_fit_whitening.cpp:49) | `main`, line 49 | Learned-summary whitening and initial tolerance. |
| [nfkb/inference/nfkb_calibrate_tau.cpp](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_calibrate_tau.cpp:32) | `main`, line 32 | NF-kB tilt calibration. |
| [nfkb/inference/nfkb_guided_abc_smc.cpp](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_guided_abc_smc.cpp:42) | `main`, line 42 | Forward/tilted NF-kB inference. |
| [nfkb/inference/nfkb_abc_experiment.cpp](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_abc_experiment.cpp:208) | `main`, line 208 | NF-kB inferential accuracy. |
| [nfkb/inference/nfkb_summary_stability.cpp](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_summary_stability.cpp:60) | `main`, line 60 | Discretization effects on learned summaries. |

The currently reusable parts that should be extracted are **functions inside these programs**, not their main functions. Training remains in Python. The C++ network wrapper loads a trained network; it does not train one.

## 3 Confirmed issues to address before broader refactoring

### HH worker configuration

[Population accessors](/Users/perojov/Projects/CASRProject/release/include/sim/models/hodgkin_huxley.hpp:30) store Nm/Nh/Nn in thread-local variables initialized to 2000. [The release HH inference driver](/Users/perojov/Projects/CASRProject/release/experiments/hodgkin_huxley/hh_guided_abc_smc.cpp:295) sets them on the main thread; its simulator callback at line 350 does not set them again. [The guided sampler](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:1204) invokes that callback in newly created workers, even when the requested worker count is one.

A compiled probe prints:

```text
main Nm=200
worker Nm=2000
```

Consequently, a non-default population configured by this release driver is not propagated to those worker simulations. The new standalone HH example sets populations inside its simulator callback and avoids this problem. Fix model configuration ownership before exposing a simpler public interface. An immutable model/configuration object passed to the simulator is preferable; setting each worker explicitly is a smaller immediate fix.

This conclusion concerns the inspected release sources. Determining the settings used for past results requires checking the exact archived source/binary and run metadata.

### Conflicting log sum exp declarations

[The sampler's logsumexp](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:712) and [The cached calibration logsumexp](/Users/perojov/Projects/CASRProject/release/include/abc/tau_calibration.hpp:200) are in the same namespace. The latter has a default second argument, so both accept a one-argument call.

Confirmed with the compiler:

- Include abc_smc.hpp followed by tau_calibration.hpp and call `abc::logsumexp(vector)`: ambiguous call.
- Reverse that include order, without calling anything in main: compilation already fails in sampler helper definitions.

The former third, private implementation in `LogitParticleCloudProposal` was archived with that feature on 6 December 2026. Share one numerical primitive between the remaining implementations with explicit handling of empty inputs and all-minus-infinity inputs. This is a concrete correctness/usability issue, not just duplicated lines.

### NF kB configuration ownership

[NFkB::omega_ref](/Users/perojov/Projects/CASRProject/release/include/sim/models/nfkb.hpp:518) uses a process-global static double. It is **not thread-local**. Concurrent reads after one-time setup are different from concurrent calls to set_omega.

Earlier example documentation described this setting as thread-local; that description was incorrect. The [new NF-kB simulator callback](/Users/perojov/Projects/CASRProject/release/examples/nfkb/inference.cpp:33) calls the setter inside simulations, which is safe with its default single worker but would introduce concurrent writes if the thread count were increased. Pass immutable configuration or initialize a shared fixed omega before starting workers; do not write it in each worker.

This is another reason to replace hidden model state with an explicit model object. The default serial smoke run does not exercise this race.

### Repeated proposal factorization

[mixture_log_q](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:801) reconstructs a Gaussian kernel from the entire previous population for every density evaluation. [draw_proposals](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:765) also constructs one for each batch. The proposal population is fixed during a round, so this is avoidable repeated covariance/Cholesky work. A proposal object should own one kernel and provide sampling and density evaluation from the same cached state. This is a performance recommendation; changing it still needs numerical regression checks.

## 4 Duplication and what can be consolidated

| Repetition | Evidence | Recommended action |
| --- | --- | --- |
| Exact binary training-data writer copies | `write_prior_tensor_bin`: [LV 56](/Users/perojov/Projects/CASRProject/release/experiments/lotka_volterra/inference/lv_prepare_data.cpp:56), [Repressilator 46](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/repressilator_prepare_data.cpp:46), [NF-kB 66](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_prepare_full11_data.cpp:66). A tokenized function-body comparison found identical bodies. | Extract one IO writer and replace the three local copies with calls. Preserve headers, dtype, species ordering and parameter ordering byte-for-byte. This is a good first removal. |
| Exact comma-separated double parsers | `parse_csv_doubles`: [LV 143](/Users/perojov/Projects/CASRProject/release/experiments/lotka_volterra/inference/abc_experiment.cpp:143), [Repressilator 145](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/repressilator_abc_experiment.cpp:145), [NF-kB 42](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_abc_experiment.cpp:42). Identical tokenized bodies. | Extract once into application parsing support. Not core statistical functionality. |
| Three log-sum-exp implementations | Sampler 712, cached calibration 200, cloud proposal 197, linked above. Their non-finite handling differs. | One tested numerical primitive; remove the duplicate implementations after preserving required edge-case behavior. Also resolves the overload conflict. |
| HH reflection in two places | [HodgkinHuxley::reflect01](/Users/perojov/Projects/CASRProject/release/include/sim/models/hodgkin_huxley.hpp:118) versus [Reflect01Fast::reflect01](/Users/perojov/Projects/CASRProject/release/include/sim/boundary.hpp:31). Same folding boundary intent, different fast path. | One canonical reflection helper or delegation to the boundary policy. Check large overshoots, negative inputs and floating-point edge cases before replacing either. |
| Tilt diagnostics computed independently | [compute_tilted_weights](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:973) plus add_tilting_diagnostics versus [tau_stats](/Users/perojov/Projects/CASRProject/release/include/abc/tau_calibration.hpp:212). Both calculate finite-bank ESS and free energy. | Share the finite-bank tilt calculation; retain separate wrappers returning the data each caller needs. A finite probe confirmed agreement in ESS/free energy for equal squared scale; that alone is not full equivalence coverage. |
| Common scalar-step fallback | [step_ode_sde_ode](/Users/perojov/Projects/CASRProject/release/include/sim/casr_steppers.hpp:66) and [step_ode_sde](/Users/perojov/Projects/CASRProject/release/include/sim/casr_steppers.hpp:138) repeat additive-diffusion fallback and extinction guards. | Extract shared scalar helpers if useful; retain the distinct ODE/noise compositions and boundary checks at their respective substeps. |
| Repeated Gaussian calibration orchestration | [LV calibration block](/Users/perojov/Projects/CASRProject/release/experiments/lotka_volterra/inference/lv_fit_whitening.cpp:139), [Repressilator block](/Users/perojov/Projects/CASRProject/release/experiments/repressilator/inference/rep_fit_whitening.cpp:196), [NF-kB block](/Users/perojov/Projects/CASRProject/release/experiments/nfkb/inference/nfkb_fit_whitening.cpp:144), [HH block](/Users/perojov/Projects/CASRProject/release/experiments/hodgkin_huxley/hh_fit_whitening.cpp:168) repeat mean/covariance, Cholesky whitening and tolerance fitting. | Add a shared fit-from-summaries routine. Model-specific observation loading, neural preprocessing, dimensions and diagnostics stay in adapters. These whole programs are not interchangeable. |
| NF-kB propensities expressed twice | [propensities](/Users/perojov/Projects/CASRProject/release/include/sim/models/nfkb.hpp:104) evaluates the whole reaction vector; [reaction_propensity](/Users/perojov/Projects/CASRProject/release/include/sim/models/nfkb.hpp:188) selects one reaction. | Share underlying biological formulas where practical. Retain optimized whole-vector and single-reaction access paths; calling every single-reaction path independently could repeat expensive Hill calculations. |
| Observation readers and output writers | LV reader in Gaussian calibration; NF-kB reader in nfkb_common; Repressilator reader in its calibration program; others in accuracy programs. | Share table parsing but keep explicit model-specific column selection. Formats differ, so this is an adapter consolidation rather than deleting supposedly identical readers. |
| Single and batch network evaluation | [NeuralSummary::operator()](/Users/perojov/Projects/CASRProject/release/include/abc/neural_summary.hpp:27) and [summarize_paths](/Users/perojov/Projects/CASRProject/release/include/abc/summary_whitening.hpp:372). | Expose both through one summary interface, with single-path evaluation as a convenience adapter. Retain batching and preserve float conversion/preprocessing. |
| Metadata compatibility alias | [load_lv_metadata](/Users/perojov/Projects/CASRProject/release/include/abc/summary_whitening.hpp:178) directly calls load_dataset_metadata. | A harmless compatibility wrapper. Use the generic name in new code; there is little benefit to breaking old callers merely to remove it. |

The exact-copy scan compared comment/whitespace-independent function bodies of at least 45 tokens across include and src. Its confirmed clone groups were the writer and parser above. The other rows are manually inspected semantic overlap, not claims that complete functions or programs are identical.

### Similar functions that must not simply be deleted

- **Two quantiles:** [util::quantile](/Users/perojov/Projects/CASRProject/release/include/utilities.hpp:18) interpolates between adjacent values. [weighted_quantile](/Users/perojov/Projects/CASRProject/release/include/abc/summary_whitening.hpp:583) selects a weighted empirical order statistic. A compiled probe gives **5 versus 0** for values [0,10] with equal weights. Replacing one with the other can change tolerances and subsequent results.
- **Two scalar compositions:** ODE-SDE and ODE/2-SDE-ODE/2 are different methods.
- **Full and half Brownian increments:** related adapters preserve different noise layouts and coupling; they are not removable duplication.
- **Generic versus NF-kB drift:** the Kn clipping threshold and cached flows need the NF-kB specialization.
- **Whitening versus proposal covariance:** both use covariance calculations, but unweighted sample covariance with ridge is not the same operation as twice weighted particle covariance.
- **Different model observation maps:** selecting three proteins, selecting eleven NF-kB states and adding LV measurement noise serve different observation models.
- **HH model/grid wrappers:** the custom final partial step and recording cadence need preservation if the stepping loop is shared.

### Why the two ABC SMC engines cannot be merged mechanically

| Feature | forward_abc_smc at line 97 | guided_abc_smc at line 1098 |
| --- | --- | --- |
| Simulator contract | Pointer to full parameter vector; returns double path | Full parameter vector object; copied to float tensor for summaries |
| Summary contract | One path at a time; user-supplied distance | Batch summaries, whitening and fixed Euclidean squared distance |
| Default round zero | Prior population, infinite tolerance; initializes next tolerance | Rejection at configured finite initial tolerance |
| Proposal support handling | Perturbations outside support count as proposals but need not be simulated | draw_proposals rejection-samples supported parameters before bank evaluation |
| Proposal batch policy | Remaining-particle-dependent batches at [line 512](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:512); single worker can avoid final surplus evaluations | Fixed batches of particle count at [line 1252](/Users/perojov/Projects/CASRProject/release/include/abc/abc_smc.hpp:1252); last batch can evaluate unused candidates |
| Tolerance update | Configurable distance quantile | Median bank statistic, square root, and a 0.9 fallback if no decrease |
| Extra capabilities | Initial cloud/box proposals and optional quantile switch | Tilt guidance, bank diagnostics, recalibration hooks |
| Results and stopping | ABCSMCResult and round callbacks | BankABCSMCResult, detailed diagnostics and incomplete-round stop metadata |

In guided_abc_smc, eval_batch_size controls inner memory/evaluation chunks, **not** the outer proposal batch or acceptance stopping point. This matters when comparing simulation counts. The two engines share enough mathematics to share internal helpers, but their default execution is not output-equivalent. A first public interface can dispatch to the existing engines while keeping their behavior explicit.

## 5 Header and source placement

**Keep the template numerical core in headers.** solve, substep and schedule templates generally need definitions visible where they are instantiated. Header-only code is not intrinsically misplaced. Boundary policies, small model formulas and parameter types are also reasonable header contents.

**Move reusable wrappers out of application folders.** The three *_common.hpp headers are the clearest placement issue. Their simulation functions should be available from public model solver headers; channel selection and CSV loading should be separated.

**Split responsibility, not every function.** summary_whitening.hpp currently combines fundamental containers, generic mathematics, model-specific CSV parsing, neural evaluation and calibration persistence. abc_smc.hpp combines two engines, proposals, tilt mathematics, diagnostics and formatting. Separate these into a few coherent modules: types; numerical/statistical support; summaries; IO; calibration; inference.

**Non-template IO can use C++ implementation files if that helps build times.** It is also legitimate to leave small helpers inline initially. Moving them to .cpp requires an actual library target and links from all clients; it is not just a filename change.

[CMake currently builds executable targets](/Users/perojov/Projects/CASRProject/release/CMakeLists.txt:24) with private include directories. It does not expose a reusable library target or installation/export rules. Start with one INTERFACE target for the header-only core and a small public header; add a compiled library only when non-template implementation files justify it. Keep Torch optional.

**Keep biology independent of summary learning and inference.** Move HH voltage summaries into a summary module. Eventually separate large HH/NF-kB numerical adapters from their rate definitions, but preserve their current mathematics during that move.

## 6 A simpler interface for biologists

For a built-in model, a user should configure:

1. Named biological parameters and initial state.
2. Numerical method, integration step, observation spacing, duration and seed.
3. Observed channels and measurement noise.
4. Prior bounds for named inferred parameters.
5. Summary choice or trained network, particle count, bank size and rounds.
6. Input and output paths.

They should not need raw parameter pointers, parallel parameter-index arrays, component-major indexing, variadic templates, HalfBlock/FullBlock definitions, thread-local setters, whitening matrix assembly or custom result callbacks.

The current demonstration trajectories expose numerical schedule construction because I put that machinery directly into those files. That is useful for developing numerical methods, but too low-level for the beginner-facing examples. Keep one advanced numerical example separately and have ordinary examples use named, predefined methods. The self-contained hand-written-summary examples should remain clearly distinct from paper reproduction workflows using learned summaries.

A **design sketch only**, not an API that exists yet:

```cpp
// All configuration remains in the C++ file.
auto model = casr::HodgkinHuxley::with_parameters(parameters);
auto path = casr::simulate(model, simulation_settings);
path.save_csv(output_csv);

auto observations = casr::load_observations(observed_csv);
auto posterior = casr::infer(
    model, observations, prior, summary, inference_settings);
posterior.save(output_directory);
```

Implementation can dispatch to the existing model-specific solvers internally. A new named interface does not require replacing the tested stepping functions. It should make method availability explicit: for example, NF-kB's built-in splitting is NDN, while LV and Repressilator have specific Lamperti schedules.

### Suggested order of work

1. **Correct configuration ownership and resolve the log-sum-exp collision.** Add a real HH worker-configuration regression test and include-order compilation checks. Fix the inaccurate NF-kB example note and avoid concurrent setter writes.
2. **Consolidate low-risk exact copies.** Shared binary writer and parsing helpers, with byte-for-byte output checks.
3. **Promote existing model solver wrappers and add a small public facade.** Preserve methods, seeds, observation layout, boundary policies and rate scaling. Replace advanced schedules in the beginner examples with that facade.
4. **Separate IO, summary evaluation and calibration math.** One shared fit-from-summaries entry point can remove repeated calibration blocks.
5. **Only then consider sharing ABC engine internals.** Lock down initialization, tolerance units/ties, proposal accounting, bank likelihoods, stopping and result serialization before any unification.

For the GitHub README, a short installation section, one model configuration, a simulation call, a figure generated from its CSV, and a link to inference examples should suffice. This detailed inventory belongs in developer documentation rather than the front-page README.

## 7 Verification and limits

- All five existing non-Torch CTest targets pass: rejection_bank, tilting_mechanism, nfkb_paired_pipeline, inference_smoke and example_integrators.
- Standalone compiled probes reproduced HH main/worker population mismatch and the log-sum-exp overload/include-order compilation failures.
- A finite-value probe compared ESS/free energy between bank and cached calibration implementations; a separate probe demonstrated the different median conventions.
- These tests do not establish full equivalence of the two ABC engines or validate historical paper runs. The current Gaussian toy thread test does not catch model configuration propagation.
- Source code was reviewed without changing implementation files. This report is the only new repository file produced for this request.

## Linux observation regression comparison — 10 December 2026

GitHub Linux CI exposed a bitwise comparison between std::normal_distribution(0, sd) and sd * std::normal_distribution(0, 1). The library may evaluate those equivalent expressions with different rounding. The reference-loop comparison now allows eight machine epsilons scaled by output magnitude; exact seeded repeatability of observe_trajectory remains required. Production simulation/observation code is unchanged.

Torch CI also found the generic learned-summary example passing the removed fourth argument to write_round_summary_csv. Updated that call to the current three-argument interface.
