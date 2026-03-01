# HIL + SLM Integration Checklist

## SLM Contract and Integration
- [ ] **SLM contract doc frozen**: Define request/response schema, status lifecycle (`queued -> in_transit -> processing -> done|failed`), error codes, and size limits.
- [ ] **SLM versioning in results**: Include model name/version/hash in every posted result.
- [ ] **SLM timeout/retry policy**: Document chunk timeout, job timeout, retry count, and duplicate-result handling.
- [ ] **SLM staging test passed**: Run at least 3 file types (CSV/JSON/TXT) end-to-end and confirm correct summaries/status transitions.

## Pi HIL Bring-up and Stability
- [x] **Pi node connectivity stable**: Pi reaches CEN `/status`, registers, heartbeats, and stays connected for a sustained run.
- [ ] **HAL timing instrumentation added**: Log monotonic tick timing, control-loop latency, and missed tick count.
- [ ] **HAL sync validated**: Verify behavior under slow and fast tick presets with no unsafe motion behavior.
- [ ] **Pi thermal/inference soak test**: Run sustained ML inference and record CPU, temp, throttling, and p95/p99 latency.

## Scenario and Routing Evaluation
- [ ] **Scenario matrix executed**: Run same-plane, multi-plane, and counter-rotating scenarios with fixed seeds.
- [ ] **Per-scenario metrics captured**: Delivery %, drop %, avg latency, avg hops, and handoff/flap rate.
- [ ] **A/B routing evaluation complete**: Compare `heuristic` vs `ml_shadow` vs `ml_live` over repeated runs (mean/std reported).

## ML Reliability and Reproducibility
- [ ] **Feature schema contract frozen**: Training and inference feature order/types validated and locked.
- [ ] **Fallback behavior verified**: If model load/inference fails, node cleanly falls back to heuristic and logs reason.
- [ ] **Reproducibility artifacts saved**: For each run: OEF, seed, config, model hash, logs, summary output.

## Demo and Deliverables
- [ ] **Demo runbook finalized**: One repeatable command sequence for CEN + nodes + mission UI + SLM job demo.
- [ ] **Acceptance evidence package ready**: Screenshots, logs, metrics tables, and pass/fail checklist exported.
- [ ] **Final technical report complete**: Hardware setup, software architecture, data flow, validation results, limitations, and future work.
- [ ] **Ownership/hand-off clarified**: Mark each item with owner (`You`, `SLM team`, `Joint`) and due date.


## Plug-and-Play HIL Readiness
- [ ] **One-command startup per role**: Provide `start_cen` (laptop) and `start_node` (Pi) scripts with no manual env typing.
- [ ] **Auto-discovery/config**: Node loads a single config source (`.env` or JSON) for `CEN IP`, `node_id`, and HAL mode.
- [ ] **Preflight checks before launch**: Validate CEN reachability, I2C availability, HAL imports, and required files; fail with clear errors.
- [ ] **Safe defaults and fallback**: If HAL/ML fails, automatically fall back to safe mode (`stop` / heuristic) instead of crashing.
- [ ] **Health visibility**: Expose clear runtime health (connected, heartbeat OK, last tick age, HAL state, model state).
- [ ] **Reproducible run profiles**: Add `demo`, `stress`, and `long-run` presets to make runs consistent across teammates.
