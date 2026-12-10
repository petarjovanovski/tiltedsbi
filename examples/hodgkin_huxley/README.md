# Stochastic Hodgkin–Huxley examples

All configuration lives inside `trajectory.cpp` and `inference.cpp`: edit the
paths, model parameters, prior, numerical method, time grid, seed, particle
count and rounds there, then rebuild. **The executables take no arguments.**
Run the following commands from the **release directory**.

```bash
cmake -S . -B build -DUSE_TORCH=OFF
cmake --build build --target example_hh_trajectory example_hh_inference -j 2
python3 -m pip install numpy scipy matplotlib

./build/example_hh_trajectory
python3 examples/hodgkin_huxley/plot_trajectory.py
./build/example_hh_inference
python3 examples/hodgkin_huxley/plot_marginals.py
```

Strang splitting or EuM; seven hand-written voltage summaries. Infer `gNa` and `gK`, fixing `gL` and channel population sizes. Defaults: 256 particles, five rounds, 128 pilot trajectories.

Output is saved under `data/hh_example/`: `observed.csv`, `observed.png`,
and `posterior/round_XX.csv`, `posterior/round_summary.csv`,
`posterior/marginals.png`. The two Python files have editable input/output
paths near the top. Set `truth = None` when the true parameters are unknown.

These are self-contained forward ABC-SMC examples with `P=1`, one worker,
known initial conditions and no measurement noise. Round 0 is the prior;
subsequent tolerances are medians of the previous accepted distances. Inference
can stop early below 1.5% acceptance. Choose a new output directory in the C++
configuration before repeating inference; existing inference results are not overwritten.

Observations must have columns `t,V,m,h,n` and uniformly spaced times.
Only voltage is summarized; the first row supplies the initial state. This
example integrates directly on that grid, so provide sufficiently dense
observations. Match channel population sizes and fixed parameters to the data.
The pilot standardizes summary coordinates by their prior-predictive SDs.

Particle CSVs contain the inferred parameters and normalized weights. The
Python plot uses weighted SciPy Gaussian KDEs, with one column per completed
round. `round_summary.csv` records actual inference trajectory counts and
reports the pilot count separately; do not sum the repeated pilot column over
rounds. Proposals outside prior support do not trigger a simulation.

`support.hpp` and `plotting.py` in the parent examples directory share file IO,
summary and plotting utilities. Model setup, integrator selection, prior and
ABC-SMC call remain visible in each model's C++ files. The HH noise settings
and NF-κB system size are thread-local and are set inside simulator callbacks.
