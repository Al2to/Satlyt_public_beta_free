from typing import Dict, List, Optional, Tuple


FEATURE_ORDER = [
    "cand_to_dst_km",
    "delta_dst_km",
    "cand_cpu_load",
    "cand_compute_queue",
    "cand_service_rate",
    "cand_health_bad",
    "self_cpu_load",
    "self_compute_queue",
    "self_service_rate",
    "self_health_bad",
    "delay_s",
    "snr_dB",
    "time_to_next_down_s",
]


class MLP13:
    def __init__(self):
        self.enabled = False
        self.reason = "not_loaded"
        self._torch = None
        self.model = None

    def load(self, model_path: str) -> bool:
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
        except Exception as e:
            self.reason = f"torch_import_failed: {e}"
            self.enabled = False
            return False

        class Net(nn.Module):
            def __init__(self, sd):
                super().__init__()
                linear_weight_keys = sorted(
                    [k for k in sd.keys() if k.startswith("network.") and k.endswith(".weight")],
                    key=lambda k: int(k.split(".")[1]),
                )
                if not linear_weight_keys:
                    raise RuntimeError("no network.*.weight keys found in checkpoint")

                max_idx = max(int(k.split(".")[1]) for k in linear_weight_keys)
                modules = [nn.Identity() for _ in range(max_idx + 1)]

                linear_indices = []
                for wk in linear_weight_keys:
                    idx = int(wk.split(".")[1])
                    w = sd[wk]
                    if len(w.shape) != 2:
                        raise RuntimeError(f"unsupported tensor shape for {wk}: {tuple(w.shape)}")
                    out_dim = int(w.shape[0])
                    in_dim = int(w.shape[1])
                    modules[idx] = nn.Linear(in_dim, out_dim)
                    linear_indices.append(idx)

                # Fill gaps between linears with ReLU (common MLP pattern).
                for a, b in zip(linear_indices, linear_indices[1:]):
                    for i in range(a + 1, b):
                        modules[i] = nn.ReLU()

                self.network = nn.Sequential(*modules)

            def forward(self, x):
                return self.network(x)

        try:
            obj = torch.load(model_path, map_location="cpu")
            sd = None
            if isinstance(obj, dict):
                sd = obj.get("model_state") or obj.get("state_dict") or obj.get("model_state_dict")
            if sd is None and isinstance(obj, dict):
                # Some checkpoints save state_dict directly.
                keys = list(obj.keys())
                if keys and all(isinstance(k, str) for k in keys):
                    sd = obj
            if sd is None:
                self.reason = "unsupported_checkpoint_format"
                self.enabled = False
                return False

            model = Net(sd)
            model.load_state_dict(sd, strict=False)
            model.eval()
            self._torch = torch
            self.model = model
            self.enabled = True
            self.reason = "ok"
            return True
        except Exception as e:
            self.reason = f"load_failed: {e}"
            self.enabled = False
            return False

    @staticmethod
    def _value(feats: Dict, key: str, default: float = 0.0) -> float:
        v = feats.get(key)
        if v is None:
            return float(default)
        try:
            return float(v)
        except Exception:
            return float(default)

    def vectorize(self, feats: Dict) -> List[float]:
        # Derive missing fields conservatively.
        cand_to_dst = feats.get("cand_to_dst_km")
        if cand_to_dst is None:
            cand_to_dst = feats.get("neighbor_to_dst")
        if cand_to_dst is None:
            cand_to_dst = 0.0

        delta_dst = feats.get("delta_dst_km")
        if delta_dst is None:
            s = feats.get("self_to_dst_km", feats.get("self_to_dst"))
            c = cand_to_dst
            if s is None or c is None:
                delta_dst = 0.0
            else:
                try:
                    delta_dst = float(s) - float(c)
                except Exception:
                    delta_dst = 0.0

        cand_service = feats.get("cand_service_rate")
        if cand_service is None:
            cand_service = feats.get("cnad_service_rate")
        if cand_service is None:
            cand_service = feats.get("neighbor_service_rate")

        mapped = {
            "cand_to_dst_km": cand_to_dst,
            "delta_dst_km": delta_dst,
            "cand_cpu_load": feats.get("cand_cpu_load", feats.get("neighbor_cpu_load")),
            "cand_compute_queue": feats.get("cand_compute_queue", feats.get("neighbor_compute_queue")),
            "cand_service_rate": cand_service,
            "cand_health_bad": feats.get("cand_health_bad"),
            "self_cpu_load": feats.get("self_cpu_load"),
            "self_compute_queue": feats.get("self_compute_queue"),
            "self_service_rate": feats.get("self_service_rate"),
            "self_health_bad": feats.get("self_health_bad"),
            "delay_s": feats.get("delay_s"),
            "snr_dB": feats.get("snr_dB"),
            "time_to_next_down_s": feats.get("time_to_next_down_s"),
        }
        return [self._value(mapped, k, 0.0) for k in FEATURE_ORDER]

    def score_candidates(self, candidate_features: Dict[str, Dict]) -> Dict[str, float]:
        if not self.enabled or self.model is None or self._torch is None:
            return {}
        torch = self._torch
        out: Dict[str, float] = {}
        with torch.no_grad():
            for cand, feats in candidate_features.items():
                x = self.vectorize(feats)
                t = torch.tensor([x], dtype=torch.float32)
                y = self.model(t)
                try:
                    score = float(y.reshape(-1)[0].item())
                except Exception:
                    score = 0.0
                out[cand] = score
        return out

    def pick_best(self, candidate_features: Dict[str, Dict]) -> Optional[Tuple[str, Dict[str, float]]]:
        scores = self.score_candidates(candidate_features)
        if not scores:
            return None
        best = max(scores.items(), key=lambda kv: kv[1])[0]
        return best, scores
