# HIL + SLM Integration Checklist

## SLM Contract and Integration
- [ ] **SLM contract doc frozen**: Define request/response schema, status lifecycle (`queued -> in_transit -> processing -> done|failed`), error codes, and size limits.
- [ ] **SLM versioning in results**: Include model name/version/hash in every posted result.
- [ ] **SLM timeout/retry policy**: Document chunk timeout, job timeout, retry count, and duplicate-result handling.
- [ ] **SLM staging test passed**: Run at least 3 file types (CSV/JSON/TXT) end-to-end and confirm correct summaries/status transitions.

## Pi HIL Bring-up and Stability
- [x] **Pi node connectivity stable**: Pi reaches CEN `/status`, registers, heartbeats, and stays connected for a sustained run.
- [x] **HAL timing instrumentation added**: Log monotonic tick timing, control-loop latency, and missed tick count.
  Why checked: `node_agent.py` now tracks monotonic tick delta/jitter, missed tick and overrun counters, and control-loop latency (including p95/p99 in telemetry) and writes per-tick timing logs to `sat-XX_tick_timing_log.csv`.
- [ ] **HAL sync validated**: Verify behavior under slow and fast tick presets with no unsafe motion behavior.
- [ ] **Pi thermal/inference soak test**: Run sustained ML inference and record CPU, temp, throttling, and p95/p99 latency.

## Scenario and Routing Evaluation
- [ ] **Scenario matrix executed**: Run same-plane, multi-plane, and counter-rotating scenarios with fixed seeds.
- [ ] **Per-scenario metrics captured**: Delivery %, drop %, avg latency, avg hops, and handoff/flap rate.
- [ ] **A/B routing evaluation complete**: Compare `heuristic` vs `ml_shadow` vs `ml_live` over repeated runs (mean/std reported).

## ML Reliability and Reproducibility
- [ ] **Feature schema contract frozen**: Training and inference feature order/types validated and locked.
- [ ] **Fallback behavior verified**: If model load/inference fails, node cleanly falls back to heuristic and logs reason.
- [x] **Reproducibility artifacts saved**: For each run: OEF, seed, config, model hash, logs, summary output.
  Why checked: `benchmark_matrix.py` writes per-run `manifest.json` (scenario/model/config hashes + seed/config) and archives packet/routing logs per run folder under `logs/benchmarks/`.

## Demo and Deliverables
- [ ] **Demo runbook finalized**: One repeatable command sequence for CEN + nodes + mission UI + SLM job demo.
- [ ] **Acceptance evidence package ready**: Screenshots, logs, metrics tables, and pass/fail checklist exported.
- [ ] **Final technical report complete**: Hardware setup, software architecture, data flow, validation results, limitations, and future work.
- [ ] **Ownership/hand-off clarified**: Mark each item with owner (`You`, `SLM team`, `Joint`) and due date.


## Plug-and-Play HIL Readiness
- [x] **One-command startup per role**: Provide `start_cen` (laptop) and `start_node` (Pi) scripts with no manual env typing.
  Why checked: Added `start_cen.py` and `start_node.py` wrappers with profile-driven defaults.
- [x] **Auto-discovery/config**: Node loads a single config source (`.env` or JSON) for `CEN IP`, `node_id`, and HAL mode.
  Why checked: `start_node.py` now supports `--config-source auto|json|env` and loads defaults from `node_launch_config.json` (or `.env`) for `cen_base`, `node_id`, `hal_mode`, and related launch settings.
- [x] **Preflight checks before launch**: Validate CEN reachability, I2C availability, HAL imports, and required files; fail with clear errors.
  Why checked: `start_cen.py` and `start_node.py` now perform preflight validation (scenario/model existence, CEN reachability/status) before launching.
- [x] **Safe defaults and fallback**: If HAL/ML fails, automatically fall back to safe mode (`stop` / heuristic) instead of crashing.
  Why checked: `node_agent.py` now activates explicit safe fallback on HAL init/runtime errors (`hal_mode=stop`) and ML load failures (`routing_mode=heuristic`) with telemetry-exposed fallback reason/state.
- [x] **Health visibility**: Expose clear runtime health (connected, heartbeat OK, last tick age, HAL state, model state).
  Why checked: `core/mission_ui.py` now renders a runtime health table with per-node connection state, heartbeat age/OK, last tick age, HAL state, model state, routing mode, and safe fallback indicators.
- [x] **Reproducible run profiles**: Add `demo`, `stress`, and `long-run` presets to make runs consistent across teammates.
  Why checked: Added `run_profiles.json` with `demo`, `stress`, `long-run`, plus `pi-safe` profile for lower-risk hardware runs.

## Benchmark and Reproducibility Automation
- [x] **One-click benchmark command**: Run all routing modes (`heuristic`, `ml_shadow`, `ml_live`) across the scenario matrix and emit one comparison report.
  Why checked: Added `benchmark_matrix.py` to run scenario x mode x repeat sweeps and generate `comparison_report.csv`.
- [x] **Run manifest hashing**: Save scenario hash, model hash, and config hash per run for strict reproducibility.
  Why checked: Benchmark writes `scenario_sha256`, `model_sha256`, and `config_sha256` in each run `manifest.json`.
- [x] **Run registry completed**: Persist run metadata (`seed`, `scenario`, `routing_mode`, model version/hash, node map, hardware/software endpoint ownership).
  Why checked: Benchmark appends run rows to `logs/benchmarks/run_registry.csv` with key run metadata and output paths.
- [x] **Artifact bundle export**: One-click export of logs, summaries, screenshots, and manifest into a single zip.
  Why checked: Benchmark zips each benchmark output tree (`benchmark_<ts>.zip`) including manifests, raw logs, and report CSVs.

## Testbed Freedom Features
- [x] **Scenario packs/templates**: Provide reusable JSON templates (same-plane, multi-plane, counter-rotating, high-density contacts).
  Why checked: Added reusable templates under `scenario_templates/` and `generate_scenario_pack.py` to produce pack scenarios.
- [x] **Fault injection controls**: Add toggles for node dropout, delayed heartbeat, forced handoff, and traffic/loss bursts.
  Why checked: Added fault-plan support in `benchmark_matrix.py` (`--fault-plan-path`/`--fault-plan-json`) with example `fault_plan_example.json` for dropout, heartbeat delay, leader handoff, traffic burst, and loss burst.
- [x] **Deterministic replay mode**: Replay a prior run from recorded artifacts using the same seed/scenario/config.
  Why checked: Added `reproduce_run.py` to replay from per-run `manifest.json` using same scenario/mode/seed/config and optional fault plan.
- [ ] **Hardware slot mapping layer**: Keep `sat-01..sat-05` as hardware slots with explicit mapping from arbitrary scenario node IDs.
- [ ] **Experiment profile presets expanded**: Add `pi-safe` and other role-based presets in addition to `demo`, `stress`, `long-run`.

## Definition of Done (Completion Criteria)
- [ ] **Minimum repeats for statistics**: For every `scenario x routing_mode`, run at least 3 repeats (`N >= 3`) so mean/std fields (for example `avg_latency_s_std`) are valid.
- [x] **Pass/fail thresholds defined**: Document explicit acceptance thresholds for delivery rate, drop rate, latency (avg/p95), and handoff/flap rate per scenario profile (`demo`, `stress`, `long-run`).
  Why checked: Added `benchmark_requirements.json` with profile-specific thresholds and `benchmark_matrix.py` now emits `pass_fail_report.csv` against those thresholds.
- [ ] **Mission control security scope stated**: Document and validate minimum testbed security controls for mission control (auth/access boundary, logging/audit trail, and safe command handling), or explicitly mark as out-of-scope with rationale.
- [x] **Replication package standardized**: Define required artifact bundle structure (`run_manifest`, raw packet logs, summary CSV/report, config/model hashes, screenshots) and provide one reproduction command that regenerates the same outputs.
  Why checked: Added `REPLICATION_PACKAGE.md` with fixed artifact structure and reproduction command (`reproduce_run.py --manifest ...`), plus automation for minimum-matrix execution.
- [ ] **ML evaluation policy frozen**: Document train/val/test split strategy, teacher/labeling heuristic, and class-imbalance handling so model comparison results are reproducible and reviewable.
