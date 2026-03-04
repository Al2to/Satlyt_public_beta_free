# Project TODO (Full Scope)

This is the consolidated project checklist based on the capstone spec and current repo state.

## Demo (Immediate)
1. Freeze a demo scenario with consistent satellite IDs.
2. Make traffic generation deterministic or configurable (avoid zero-packet runs).
3. Create a repeatable demo script or runbook (steps + expected outputs).
4. Validate mission UI controls (start/stop/reset/load).
5. Produce 2–3 key metrics from logs (deliveries, drops, avg latency, avg hops).

## Hardware-In-The-Loop (HIL)
1. Define a hardware abstraction layer (HAL) interface for motion/telemetry.
2. Implement Raspberry Pi robot driver (line-following input -> position/telemetry).
3. Sync timing between motion control and CEN tick loop.
4. Validate end-to-end with robot in the loop (slow/fast ticks).
5. Profile Pi CPU usage and thermal stability under load.

## Mission Control / Ops
1. Expand mission UI to show per-node telemetry (CPU, queue, health).
2. Add scenario selector (list available OEF files).
3. Add run control presets (demo, stress, long-run).
4. Add a lightweight report view (summary of run metrics).

## ML Pipeline
1. Freeze feature schema contract (training vs inference).
2. Choose and document labeling heuristic (teacher).
3. Train baseline model and export format (e.g., scikit, ONNX).
4. Add inference toggle in node agent (heuristic vs ML).
5. Add fallback behavior if inference fails.
6. Log model version/hash per decision.
7. Evaluate ML vs heuristic (delivery, latency, drops, handoff rate).

## Emulator Quality
1. Verify contact traces and OEF integrity (no missing IDs, consistent tick).
2. Validate link model parameters (delay/jitter/loss ranges).
3. Add deterministic seed option for repeatable runs.
4. Add scalability test (more sats, longer runs).

## Documentation
1. Architecture diagram (CEN, nodes, ML, UI, hardware).
2. Data flow diagram (OEF -> logs -> dataset -> model -> inference).
3. Demo runbook (commands + screenshots/metrics).
4. Final report with results, limitations, and future work.

## Stretch Goals
1. Multi-plane or heterogeneous scenarios with automated selection.
2. Mission replay mode (recorded run -> playback in UI).
3. Live plotting in UI (delivery rate, RTT, drops).
