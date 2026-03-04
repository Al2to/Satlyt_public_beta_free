# Replication Package Standard

This project uses a fixed benchmark artifact structure under:

`satellite_HIL/emulator/logs/benchmarks/benchmark_<timestamp>/`

Required files:
- `runs_raw.csv`
- `comparison_report.csv`
- `pass_fail_report.csv`
- `matrix_coverage.json`
- `<run_id>/manifest.json` (for every run)
- `<run_id>/sat-*_packet_log*.csv` raw packet/routing logs

Reproduce a prior run:

```powershell
python satellite_HIL/emulator/reproduce_run.py --manifest <path-to-manifest.json> --auto-port
```

Run full minimum matrix (uses `min_repeats` in `benchmark_requirements.json`):

```powershell
python satellite_HIL/emulator/run_minimum_matrix.py
```
