import json
import math
from datetime import datetime, timedelta, timezone


EARTH_RADIUS_KM = 6371.0
MU_EARTH_KM3_S2 = 398600.4418
C_KM_S = 299792.458


def _fmt_ts(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S.000")


def _sat_pos_km(radius_km, theta, incl_rad, raan_rad):
    # circular orbit in inclined plane, then rotate by RAAN.
    x1 = radius_km * math.cos(theta)
    y1 = radius_km * math.sin(theta) * math.cos(incl_rad)
    z1 = radius_km * math.sin(theta) * math.sin(incl_rad)
    cr = math.cos(raan_rad)
    sr = math.sin(raan_rad)
    x = x1 * cr - y1 * sr
    y = x1 * sr + y1 * cr
    z = z1
    return [x, y, z]


def generate_oef(
    out_path,
    sat_count=5,
    duration_s=3600,
    step_s=30,
    altitude_km=550.0,
    contact_cutoff_km=1500.0,
    planes=1,
    inclination_deg=53.0,
    start_iso=None,
):
    if sat_count < 2:
        raise ValueError("sat_count must be >= 2")
    if duration_s <= 0 or step_s <= 0:
        raise ValueError("duration_s and step_s must be > 0")
    if planes < 1:
        raise ValueError("planes must be >= 1")
    if contact_cutoff_km <= 0:
        raise ValueError("contact_cutoff_km must be > 0")

    if start_iso:
        start_dt = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)
    else:
        start_dt = datetime.now(timezone.utc).replace(microsecond=0)

    radius_km = EARTH_RADIUS_KM + float(altitude_km)
    incl_rad = math.radians(float(inclination_deg))
    n = math.sqrt(MU_EARTH_KM3_S2 / (radius_km ** 3))  # rad/s

    sat_ids = [f"sat-{i:02d}" for i in range(1, int(sat_count) + 1)]
    ticks = []
    num_steps = int(duration_s // step_s) + 1

    for step_idx in range(num_steps):
        t_s = step_idx * step_s
        ts = _fmt_ts(start_dt + timedelta(seconds=t_s))
        vehicles = []
        sat_pos = {}

        for i, sid in enumerate(sat_ids):
            plane_idx = i % int(planes)
            raan = (2.0 * math.pi * plane_idx) / float(planes)
            phase = (2.0 * math.pi * i) / float(sat_count)
            theta = n * t_s + phase
            pos = _sat_pos_km(radius_km, theta, incl_rad, raan)
            sat_pos[sid] = pos
            vehicles.append({"id": sid, "pos_km": pos})

        contacts = []
        for a_i in range(len(sat_ids)):
            for b_i in range(a_i + 1, len(sat_ids)):
                a = sat_ids[a_i]
                b = sat_ids[b_i]
                pa = sat_pos[a]
                pb = sat_pos[b]
                dx = pa[0] - pb[0]
                dy = pa[1] - pb[1]
                dz = pa[2] - pb[2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                up = d <= float(contact_cutoff_km)
                delay_s = d / C_KM_S
                snr_dB = max(0.0, 25.0 - (d / max(1.0, float(contact_cutoff_km))) * 20.0)
                contacts.append({
                    "a": a,
                    "b": b,
                    "up": up,
                    "distance_km": d,
                    "delay_s": delay_s,
                    "snr_dB": snr_dB,
                    "range_rate_km_s": 0.0,
                    "time_to_next_down_s": 30.0 if up else 0.0,
                    "traffic_load_a": 0.0,
                    "traffic_load_b": 0.0,
                    "elevation_a_deg": 45.0 if up else 0.0,
                    "elevation_b_deg": 45.0 if up else 0.0,
                })

        ticks.append({
            "timestamp": ts,
            "vehicles": vehicles,
            "contacts": contacts,
        })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ticks, f)

    return {
        "path": out_path,
        "sat_ids": sat_ids,
        "ticks": len(ticks),
        "duration_s": duration_s,
        "step_s": step_s,
    }
