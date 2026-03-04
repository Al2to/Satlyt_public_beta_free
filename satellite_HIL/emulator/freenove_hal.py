import os
import sys
import time


class FreenoveHardwareAdapter:
    """
    Lightweight HAL bridge for Freenove 4WD car.
    - Tries to import Freenove Server-side modules dynamically.
    - Falls back to no-op safely when unavailable.
    """

    def __init__(self, node_id, mode="line_follow"):
        self.node_id = node_id
        self.mode = mode
        self.enabled = False
        self.reason = "not_initialized"
        self.car = None
        self.last_tick_monotonic = 0.0
        self.tick_timeout_s = float(os.getenv("HAL_TICK_TIMEOUT_S", "3.0"))

        self._bootstrap()

    def _bootstrap(self):
        root = os.getenv("FREENOVE_ROOT", "")
        candidates = []
        if root:
            candidates.append(os.path.join(root, "Code", "Server"))
            candidates.append(root)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidates.append(
            os.path.abspath(
                os.path.join(
                    base_dir,
                    "..",
                    "Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi-master",
                    "Code",
                    "Server",
                )
            )
        )

        for p in candidates:
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)

        try:
            from car import Car  # type: ignore

            self.car = Car()
            self.enabled = True
            self.reason = "ok"
            self._safe_stop()
            print(f"[{self.node_id}] HAL enabled (Freenove, mode={self.mode})")
        except Exception as e:
            self.enabled = False
            self.reason = f"init_failed: {e}"
            print(f"[{self.node_id}] HAL disabled: {self.reason}")

    def _safe_stop(self):
        if not self.enabled or not self.car:
            return
        try:
            self.car.motor.set_motor_model(0, 0, 0, 0)
        except Exception:
            pass

    def on_tick(self, tick):
        if not self.enabled:
            return
        self.last_tick_monotonic = time.monotonic()

        try:
            if self.mode == "line_follow":
                # Single control-step per emulator tick.
                self.car.mode_infrared()
            elif self.mode == "stop":
                self._safe_stop()
            else:
                self._safe_stop()
        except Exception as e:
            print(f"[{self.node_id}] HAL tick error: {e}")
            self._safe_stop()

    def check_timeout(self):
        if not self.enabled:
            return
        if self.last_tick_monotonic <= 0:
            return
        if (time.monotonic() - self.last_tick_monotonic) > self.tick_timeout_s:
            self._safe_stop()

    def shutdown(self):
        self._safe_stop()
        if not self.enabled or not self.car:
            return
        try:
            self.car.close()
        except Exception:
            pass
