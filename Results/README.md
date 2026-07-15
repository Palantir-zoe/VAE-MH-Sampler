# Final Summary Results

This directory contains only the lightweight summary CSV files used for the
paper-ready numerical comparisons:

- `*_metrics_average.csv`: averages over five repeated experiments.
- `*_metrics_by_exp.csv`: per-repeat metrics for `exp_1th` to `exp_5th`.

The full chains, diagnostics, logs, and generated figures are intentionally not
tracked in git because they are large generated artifacts. To regenerate them,
run the repeat scripts from the repository root, for example:

```bash
uv run python -m src.optimization.mode_find
uv run python scripts/run_gaussian20mode_repeats.py
uv run python scripts/run_gaussian10d_repeats.py
uv run python scripts/run_gaussian2d_repeats.py
uv run python scripts/run_t2d_repeats.py
```

The scripts will recreate the corresponding `exp_*` directories locally.
