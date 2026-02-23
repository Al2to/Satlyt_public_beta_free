# Project TODO

## Data pipeline
- Validate `offline_resource_routing_stk.csv.gz` (ranges, missing values, label balance).
- Generate a small quick-run dataset to sanity-check runtime and schema.
- Freeze final ML feature list and schema contract.
- Verify feature parity between STK training data and poliastro emulator.
- Define train/val/test split strategy (time-based or episode-based).

## Training
- Define model interface (features in, candidate score out).
- Choose model format/export (scikit/ONNX).
- Establish baseline metrics for comparison.
- Explicitly define teacher/labeling heuristic.
- Handle class imbalance (sampling or weighting).
- Fix random seeds and save feature order with model.

## Inference integration
- Add a routing toggle (heuristic vs ML).
- Add a model loader stub for per-satellite inference.
- Define fallback behavior if ML inference fails.
- Log model version/hash per decision.

## Emulator evaluation
- Run A/B tests (heuristic vs ML) and log delivery/drop metrics.
- Track inference latency and decision rate.
- Log queue depth, CPU load, and health over time.
- Measure route flapping / handoff rate.
- Aggregate metrics over multiple runs (mean/std).

## Leadership
- Keep static leader for now; revisit RAFT after ML routing stabilizes.
- Explicitly document RAFT as out-of-scope.

## Hardware-in-loop
- Measure inference time on Raspberry Pi.
- Tune model size/latency; add profiling logs.
- Force CPU-only inference path.
- Run sustained inference tests (thermal stability).
- Use monotonic clock for latency measurement.

## Documentation
- System architecture diagram.
- Data flow diagram (STK -> Offline -> ML -> Emulator).
- Justification of STK vs poliastro split.
- Limitations and future work.
