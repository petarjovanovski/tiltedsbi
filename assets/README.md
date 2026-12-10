# README figure provenance

No inference was rerun.

- LV oscillations: saved paper experiment, first path, seed 42 launcher, parameters (0.5, 0.0025, 0.3), initial state (100,100), first 50 time units. Fine EuM reference h=0.0002. Coarse h=0.01,0.2,0.5; outer and scalar Strang splitting. Brownian increments were coupled by exact coarsening. Main panels share zoomed limits; full-path insets show coarse EuM excursions beyond the zoom. The same dense reference path is used throughout, without smoothing.
- LV marginals: original saved paper figure, copied unchanged. Orange: tilted ABC–SMC; blue: forward ABC–SMC; black: final forward reference; dotted line: true parameter. Five runs per method, 10,000 particles and P=50. Panel titles give the tilted (T) and forward (F) simulation budgets, which are not always identical; M denotes one million. Source plotter: experiments/plotting/plot_lotka_volterra_tilting.py, paper profile. No densities were reconstructed from summary statistics.

Internal source paths (relative to the project workspace) and SHA-256:

- `data/oscillation_preservation_20261130/results/lv/h0p01/trajectories.csv`: `64a70ca5cb9cbaab59c530fb140e0ce9b8fa06b3ac5a267f7806a7d31a0a20fa`
- `data/oscillation_preservation_20261130/results/lv/h0p2/trajectories.csv`: `435ba699024f2d1cd0d275247ea9414902338f7c9773b4fb23037a6b3ced3e1e`
- `data/oscillation_preservation_20261130/results/lv/h0p5/trajectories.csv`: `b14093feb6ce02d13805fc3871f2af8927e3bdac7ea33fb775617da48c01de72`
- `tex/Figures/lv_theta2_early_contraction.png`: `85be1ef9cc97a5c609ab35b5ca63fac285feff1afad2f86903470209eeefc6f3`

Source datasets are not included in the repository. Oscillation PNG/SVG rendered with Matplotlib/SciencePlots; the local regeneration script is scripts/render_readme_figures.py in the parent research workspace.
