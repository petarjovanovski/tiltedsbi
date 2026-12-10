# Editable examples

## Self-contained model examples

Each folder contains `trajectory.cpp`, `inference.cpp`, `plot_trajectory.py`
and `plot_marginals.py`. All executable settings and paths are configured in
the C++ source; rebuild and run without arguments. The Python scripts also
run without arguments and have their file paths near the top.

| Model | Folder | Executable prefix |
| --- | --- | --- |
| Hodgkin–Huxley | [hodgkin_huxley](hodgkin_huxley/README.md) | `example_hh_` |
| Lotka–Volterra | [lotka_volterra](lotka_volterra/README.md) | `example_lv_` |
| Repressilator | [repressilator](repressilator/README.md) | `example_rep_` |
| NF-κB | [nfkb](nfkb/README.md) | `example_nfkb_` |

For example, from the release directory:

```bash
cmake -S . -B build -DUSE_TORCH=OFF
cmake --build build --target example_lv_trajectory example_lv_inference -j 2
./build/example_lv_trajectory
python3 examples/lotka_volterra/plot_trajectory.py
./build/example_lv_inference
python3 examples/lotka_volterra/plot_marginals.py
```

Python needs NumPy, SciPy and Matplotlib. These small forward ABC-SMC examples
use explicit hand-written summaries and do not require Torch. The LV,
Repressilator and NF-κB examples illustrate the software API, rather than
reproducing the paper's trained-summary results. Those workflows follow below.

## Existing integrator example

Build the examples from the repository root. `example_integrators` works without
Torch and shows all four models, Euler–Maruyama, and explicit `HalfBlock` and
`FullBlock` schedules. It checks that the explicit LV integrations match the
helpers used by inference exactly.

```bash
cmake -S . -B build
cmake --build build -j 4
./build/example_integrators
ctest --test-dir build --output-on-failure
```

## Training and inference

Training is a separate Python step. Generate the prior-predictive data with the
model's preparation driver, then pass its two binary files to the training script.
The output directory contains the TorchScript network and `metadata.json`, which
records dimensions and preprocessing. LV uses `--log-input --clip-input-max 1e20`.
The Repressilator and NF-kB tilting networks use the training script's default
input preprocessing. All three use its default logarithmic parameter targets.

```bash
bash examples/train_summary.sh \
  data/lv_tilting_experiment_main_sigma10/prior_x_N300000_D2_T51.bin \
  data/lv_tilting_experiment_main_sigma10/prior_theta_N300000_P1.bin \
  data/lv_tilting_experiment_main_sigma10/lightning \
  --torchscript-name lv_regressor.pt --log-input --clip-input-max 1e20
```

Whiten the summaries and calibrate the tilt using the preparation pipelines in
[the main README](../README.md#reproducing-the-paper). Then build with Torch.

```bash
cmake -S . -B build-torch -DBUILD_EXPERIMENTS=ON -DUSE_TORCH=ON \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build-torch -j 4
```

[`abc_smc.cpp`](abc_smc.cpp) is a complete LV learned-summary example. Its prior,
fixed parameters, observation noise, particle count and bank size are defined in
one place. `ABCSMCConfig` specifies inference, the simulator callback supplies
trajectories, and the summary callback applies the trained network. The same
`forward_abc_smc` and `tilted_abc_smc` entry points runs forward or tilted inference according to those
settings. The example uses small development settings, with 32 particles and P=1.

```bash
./build-torch/example_abc_smc \
  data/lv_tilting_experiment_main_sigma10 \
  data/lv_tilting_experiment_main_sigma10/gaussian_calibration/tau_cached_P50_top500_medianR0p5 \
  data/example_lv_forward forward
```

Change the last argument to `tilted` and select a new output directory for the
tilted example. For model-specific drivers, the inference launcher forwards all
remaining arguments unchanged, allowing the settings to be edited explicitly.

```bash
bash examples/infer.sh lv tilted \
  --data-dir data/lv_tilting_experiment_main_sigma10 \
  --calibration data/lv_tilting_experiment_main_sigma10/gaussian_calibration/tau_cached_P50_top500_medianR0p5 \
  --sigma-obs 10 --particles 32 --P 1 --rounds 3 --threads 1 \
  --out-dir data/example_lv_tilted
```

The launcher also accepts `rep forward`, `rep tilted`, `nfkb forward`,
`nfkb tilted`, and `hh forward`, followed by the corresponding driver's options.
HH uses seven hand-written voltage summaries and its method-specific calibration.

| Model | Prior and inference setup | Integrators |
| --- | --- | --- |
| LV | [lv_guided_abc_smc.cpp](../experiments/lotka_volterra/inference/lv_guided_abc_smc.cpp) | [lv_common.hpp](../experiments/lotka_volterra/inference/lv_common.hpp) |
| Repressilator | [rep_guided_abc_smc.cpp](../experiments/repressilator/inference/rep_guided_abc_smc.cpp) | [rep_common.hpp](../experiments/repressilator/inference/rep_common.hpp) |
| NF-kB | [nfkb_guided_abc_smc.cpp](../experiments/nfkb/inference/nfkb_guided_abc_smc.cpp) | [nfkb_common.hpp](../experiments/nfkb/inference/nfkb_common.hpp) |
| HH | [hh_guided_abc_smc.cpp](../experiments/hodgkin_huxley/hh_guided_abc_smc.cpp) | [hh_solver.hpp](../include/sim/hh_solver.hpp) |

## Inferential accuracy

These experiments reuse a summary network trained on fine-step EuM simulations
while varying the inference integrator and step size. The tilting experiments
use their own datasets and networks. The existing cluster launchers define each
paper experiment, including observation design and priors.

| Model | Preparation/training | Inference |
| --- | --- | --- |
| LV | `submit_lv_obsdt2_A10000_N300k_p50_pipeline.sh` | Included in the pipeline, five seeds per solver and step |
| Repressilator | `submit_repressilator_summary_retrain_N1M_A10000.sh` | `submit_summary_retrained_posterior_runs.sh` with `SEED=42`, then repeat for 43–46 |
| NF-kB | `submit_nfkb_summary_retrain_N1M_A10000.sh` | Same posterior launcher, with `SEED=42`, then repeat for 43–46 |
| HH | `submit_hh_rejection_bankavg_pipeline.sh` | Included in the pipeline, five seeds per solver and step |

The Repressilator and NF-kB posterior launcher takes the training dependency IDs
through `REP_TRAIN_JOB` and `NFKB_TRAIN_JOB`. Run it after training completes to
use existing networks, or supply those IDs while training is still queued.
Plotting scripts accept `DATA_DIR` for the chosen dataset. The Repressilator
plot also accepts `REFERENCE_PATH` to select an archived reference explicitly.

`test_inference_smoke` runs three rounds of forward and tilted ABC-SMC on a
small Gaussian simulator, with P=1 and P=5. It checks prior support, normalized
weights and exact equality of particles and trajectory counts with one and two
worker threads. It exercises the same inference entry point as the model runs.
