# Lotka–Volterra examples

All configuration lives inside `trajectory.cpp` and `inference.cpp`: edit the
paths, model parameters, prior, numerical method, time grid, seed, particle
count and rounds there, then rebuild. **The executables take no arguments.**
Run the following commands from the **release directory**.

```bash
cmake -S . -B build -DUSE_TORCH=OFF
cmake --build build --target example_lv_trajectory example_lv_inference -j 2
python3 -m pip install numpy scipy matplotlib

./build/example_lv_trajectory
python3 examples/lotka_volterra/plot_trajectory.py
./build/example_lv_inference
python3 examples/lotka_volterra/plot_marginals.py
```

Strang splitting or EuM. Infer `theta1`, `theta2`, `theta3`. The trajectory file shows the explicit half/full/half coordinate schedule and absorbing boundary treatment.

Output is saved under `data/lv_example/`: `observed.csv`, `observed.png`,
and `posterior/round_XX.csv`, `posterior/round_summary.csv`,
`posterior/marginals.png`. The two Python files have editable input/output
paths near the top. Set `truth = None` when the true parameters are unknown.

These are self-contained forward ABC-SMC examples with `P=1`, one worker,
known initial conditions and no measurement noise. Round 0 is the prior;
subsequent tolerances are medians of the previous accepted distances. Inference
can stop early below 1.5% acceptance. Choose a new output directory in the C++
configuration before repeating inference; existing inference results are not overwritten.

The defaults use 64 particles, four rounds and a separate 64-trajectory
prior-predictive pilot for distance standardization. The summaries are each
observed channel's mean, SD and lag-one autocorrelation; the distance is
Euclidean distance divided coordinate-wise by the pilot SDs. These are small
software demonstrations, **not the paper's learned-summary inference runs**.
No network training or tilting calibration is performed. The published
workflows remain in `experiments/` and are described in the main examples README.

To use your own observations, match the named CSV columns, duration and
observation spacing in the C++ configuration. Initial conditions are configured
in the source (NF-κB uses its model's initial-state rule). The integration step
is `observation_interval / substeps`, so it divides each observation interval.

Particle CSVs contain the inferred parameters and normalized weights. The
Python plot uses weighted SciPy Gaussian KDEs, with one column per completed
round. `round_summary.csv` records actual inference trajectory counts and
reports the pilot count separately; do not sum the repeated pilot column over
rounds. Proposals outside prior support do not trigger a simulation.

`support.hpp` and `plotting.py` in the parent examples directory share file IO,
summary and plotting utilities. Model setup, integrator selection, prior and
ABC-SMC call remain visible in each model's C++ files. The HH noise settings
and NF-κB system size are thread-local and are set inside simulator callbacks.

## Separate prior-predictive and learned-summary workflow

1. `prior_predictive.cpp`: specify the prior and generate 1,000 training pairs
   with the same model, grid and noiseless observation design as `trajectory.cpp`.
2. `train_summary.py`: train a PEN summary network in Python (20 demonstration
   epochs), exporting TorchScript and preprocessing metadata.
3. `learned_inference.cpp`: load the observed trajectory and network, fit summary
   whitening from the training sample, and run forward ABC–SMC.

```bash
cmake --build build --target example_lv_prior_predictive -j 2
./build/example_lv_prior_predictive
python3 examples/lotka_volterra/train_summary.py
# Configure build-torch with USE_TORCH=ON and the libtorch CMake prefix first.
cmake --build build-torch --target example_lv_learned_inference -j 2
./build-torch/example_lv_learned_inference
```

Training data and network are under `data/lv_example/training/`; learned-summary
posteriors are under `data/lv_example/learned_posterior/`. Change the directory in
`plot_marginals.py` to plot this output. Keep priors and simulation settings matched
between preparation and inference when editing them. Network training remains
Python code; the C++ preparation program does not launch a Python subprocess.

`oscillations.cpp` is a coupled comparison of EuM and Strang splitting, with a
fine reference and CSV output. Build target: `example_lv_oscillations`. It uses
Strang splitting both across coordinates and inside each Lamperti scalar step.
