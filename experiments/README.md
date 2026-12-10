# Paper experiments

These configurable drivers reproduce the paper workflows. For short examples
with editable settings, start with [examples](../examples/README.md).

Enable the experiment executables explicitly:

```bash
cmake -S . -B build -DBUILD_EXPERIMENTS=ON
cmake --build build -j 4
```

Add `-DUSE_TORCH=ON` and the libtorch CMake prefix for learned-summary inference.

- Model folders contain preparation, whitening, calibration and inference drivers.
- `cluster/` contains Cosmos/Slurm launchers. Set `PROJECT` to the repository root
  and adapt account, partition and environment settings before submitting jobs.
- `plotting/` contains paper figure scripts, which require the corresponding run outputs.
- `calibration/` contains the initial-tolerance utility.
- Reusable Python network training remains in `../scripts/training/`.

Run commands from the repository root unless a script states otherwise. Saved
results and internal review documents are not distributed with the package.
