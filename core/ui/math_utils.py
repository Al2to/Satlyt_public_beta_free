import math
import numpy as np

def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))

def _score_band(value: float, low: float, high: float) -> float:
    """Triangular score: 1 in [low, high], falls off linearly outside."""
    v = float(value)
    if low <= v <= high:
        return 1.0
    if v < low:
        return _clamp01(v / max(1e-6, low))
    return _clamp01(high / max(1e-6, v))

def _compute_graph_metrics_from_points(points: list[list[float]], cutoff_km: float):
    n = len(points)
    if n < 2:
        return {"avg_degree": 0.0, "density": 0.0, "largest_comp_ratio": 0.0, "edge_count": 0}

    nbrs = [[] for _ in range(n)]
    edge_count = 0
    cutoff = float(cutoff_km)
    for i in range(n):
        pi = np.array(points[i], dtype=float)
        for j in range(i + 1, n):
            pj = np.array(points[j], dtype=float)
            d = float(np.linalg.norm(pi - pj))
            if d <= cutoff:
                nbrs[i].append(j)
                nbrs[j].append(i)
                edge_count += 1

    degrees = [len(x) for x in nbrs]
    avg_degree = float(np.mean(degrees)) if degrees else 0.0
    density = (2.0 * edge_count) / float(n * (n - 1))

    seen = set()
    largest = 0
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        size = 0
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            size += 1
            for nxt in nbrs[cur]:
                if nxt not in seen:
                    stack.append(nxt)
        largest = max(largest, size)
    largest_ratio = largest / float(n)

    return {
        "avg_degree": avg_degree,
        "density": density,
        "largest_comp_ratio": largest_ratio,
        "edge_count": edge_count,
    }

def _sat_pos_km(radius_km: float, theta: float, incl_rad: float, raan_rad: float):
    x1 = radius_km * math.cos(theta)
    y1 = radius_km * math.sin(theta) * math.cos(incl_rad)
    z1 = radius_km * math.sin(theta) * math.sin(incl_rad)
    cr = math.cos(raan_rad)
    sr = math.sin(raan_rad)
    x = x1 * cr - y1 * sr
    y = x1 * sr + y1 * cr
    z = z1
    return [x, y, z]

def _compute_generated_points(
    sat_count: int,
    planes: int,
    altitude_km: float,
    inclination_deg: float,
    phase: float,
):
    earth_r = 6371.0
    radius_km = earth_r + float(altitude_km)
    incl = math.radians(float(inclination_deg))
    points = []
    for i in range(int(sat_count)):
        plane_idx = i % int(max(1, planes))
        raan = (2.0 * math.pi * plane_idx) / float(max(1, planes))
        base_phase = (2.0 * math.pi * i) / float(max(1, sat_count))
        theta = base_phase + 2.0 * math.pi * phase
        points.append(_sat_pos_km(radius_km, theta, incl, raan))
    return points

def _estimate_ml_readiness(
    sat_count: int,
    ticks: int,
    packets_per_tick: int,
    episodes: int,
    k_neg: int,
    avg_degree: float,
    largest_comp_ratio: float,
    density: float,
):
    reasons = []
    risks = []

    alt_score = _score_band(avg_degree, 2.0, 20.0)
    if avg_degree < 2.0:
        risks.append("Low neighbor count; many decisions may have no viable alternatives.")
    elif avg_degree > 30.0:
        risks.append("Very dense graph; decisions may be noisy and expensive to train.")
    else:
        reasons.append("Neighbor count supports multi-candidate decisions.")

    conn_score = _score_band(largest_comp_ratio, 0.85, 1.0)
    if largest_comp_ratio < 0.85:
        risks.append("Constellation is weakly connected; many source-destination pairs may be unreachable.")
    else:
        reasons.append("Connectivity is high enough for stable route supervision.")

    decision_volume = float(max(1, episodes) * max(1, ticks) * max(1, packets_per_tick))
    volume_score = _score_band(decision_volume, 50_000.0, 5_000_000.0)
    if decision_volume < 50_000:
        risks.append("Low decision volume; model may underfit.")
    else:
        reasons.append("Decision volume is sufficient for training.")

    pos_rate = 1.0 / float(max(1, k_neg + 1))
    balance_score = _score_band(pos_rate, 0.25, 0.60)
    if pos_rate < 0.2:
        risks.append("High class imbalance from negative sampling; consider lower k-neg.")
    else:
        reasons.append("Positive/negative ratio is workable for the current learner.")

    sat_score = _score_band(float(sat_count), 20.0, 1500.0)
    if sat_count < 10:
        risks.append("Very small constellation limits topology diversity.")
    else:
        reasons.append("Constellation size offers useful topology variation.")

    density_penalty = 0.0
    if density > 0.35:
        density_penalty = min(0.25, (density - 0.35) * 0.8)
        risks.append("Link density is very high; runtime and label ambiguity may increase.")

    weighted = (
        0.28 * alt_score
        + 0.26 * conn_score
        + 0.22 * volume_score
        + 0.14 * balance_score
        + 0.10 * sat_score
    )
    weighted = max(0.0, weighted - density_penalty)
    score = int(round(100.0 * _clamp01(weighted)))

    if score >= 80:
        grade = "High"
        color = "success"
    elif score >= 60:
        grade = "Medium"
        color = "warning"
    else:
        grade = "Low"
        color = "error"

    return {
        "score": score,
        "grade": grade,
        "color": color,
        "reasons": reasons,
        "risks": risks,
        "decision_volume": int(decision_volume),
        "pos_rate": pos_rate,
    }
