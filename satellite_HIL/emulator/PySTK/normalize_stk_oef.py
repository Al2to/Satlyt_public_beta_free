# normalize_stk_oef.py
import json
import math
from collections import defaultdict
from typing import Any, Dict, List, Tuple


# ---- Helpers ----
def _as_float(x, default=0.0) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)

def _as_bool(x, default=False) -> bool:
    if isinstance(x, bool):
        return x
    if x is None:
        return default
    s = str(x).strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    return default

def _pick(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default

def _vec3(d: Dict[str, Any], keys: List[str], default=(0.0, 0.0, 0.0)) -> List[float]:
    v = _pick(d, keys, None)
    if v is None:
        return [float(default[0]), float(default[1]), float(default[2])]
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return [float(v[0]), float(v[1]), float(v[2])]
    # If STK stores x/y/z separately
    if isinstance(v, dict):
        return [
            _as_float(_pick(v, ["x", "X"], default[0])),
            _as_float(_pick(v, ["y", "Y"], default[1])),
            _as_float(_pick(v, ["z", "Z"], default[2])),
        ]
    return [float(default[0]), float(default[1]), float(default[2])]


# ---- Canonical schema enforcement ----
CANON_VEHICLE_KEYS = {"id", "pos_km", "vel_km_s", "a_km", "ecc", "inc_deg"}
CANON_CONTACT_KEYS = {
    "a","b","distance_km","range_rate_km_s","delay_s","doppler_hz","snr_dB",
    "elevation_a_deg","elevation_b_deg","azimuth_a_deg","azimuth_b_deg",
    "los","up","traffic_load_a","traffic_load_b","time_to_next_down_s"
}

def compute_time_to_next_down(ticks: List[Dict[str, Any]]) -> None:
    """
    For each tick contact pair (a,b), if up==True, compute seconds until it goes down.
    If it never goes down within the file, set to 0.0 (or you can set to large).
    """
    # assume fixed timestep from timestamps list index spacing; if you have real dt, use it
    # We'll infer dt_s from timestamp strings if possible; otherwise default 10s.
    # Your OEF uses 10s in many cases; if not, you can hardcode.
    dt_s = infer_dt_seconds(ticks) or 10.0

    # Build per-pair up sequence
    # Use sorted (a,b) as key because your file stores undirected contact with both directions implied.
    per_pair_up = defaultdict(list)  # key -> list[(ti, up, contact_dict_ref)]
    for ti, tick in enumerate(ticks):
        for c in tick.get("contacts", []):
            a = c["a"]; b = c["b"]
            key = tuple(sorted((a,b)))
            per_pair_up[key].append((ti, _as_bool(c.get("up", False)), c))

    # For each pair, walk timeline and set time_to_next_down_s
    for key, seq in per_pair_up.items():
        # Find next down index for each time index
        # Simple O(n^2) is fine for 5 sats; for bigger, optimize.
        indices = [ti for (ti, _, _) in seq]
        ups = [up for (_, up, _) in seq]
        refs = [ref for (_, _, ref) in seq]

        for i in range(len(seq)):
            if not ups[i]:
                refs[i]["time_to_next_down_s"] = 0.0
                continue
            # find j > i where up becomes False
            tdown = 0.0
            for j in range(i+1, len(seq)):
                if not ups[j]:
                    tdown = (indices[j] - indices[i]) * dt_s
                    break
            refs[i]["time_to_next_down_s"] = float(tdown)


def infer_dt_seconds(ticks: List[Dict[str, Any]]) -> float | None:
    """
    Try to infer tick dt from ISO timestamps.
    If parsing fails, return None.
    """
    try:
        from datetime import datetime
        if len(ticks) < 2:
            return None
        t0 = datetime.fromisoformat(ticks[0]["timestamp"])
        t1 = datetime.fromisoformat(ticks[1]["timestamp"])
        return (t1 - t0).total_seconds()
    except Exception:
        return None


def normalize_stk_json_to_oef(stk: Any) -> List[Dict[str, Any]]:
    """
    Accepts either:
      - already-tick-based list (preferred), or
      - dict with a 'ticks' field, etc.
    Returns canonical OEF list of ticks.
    """
    # Locate ticks array
    if isinstance(stk, list):
        ticks_in = stk
    elif isinstance(stk, dict):
        ticks_in = _pick(stk, ["ticks", "oef", "timeline", "data"], None)
        if ticks_in is None and all(k in stk for k in ("timestamp", "vehicles", "contacts")):
            ticks_in = [stk]
    else:
        raise ValueError("Unsupported STK JSON structure")

    if not isinstance(ticks_in, list) or not ticks_in:
        raise ValueError("No ticks found in STK JSON")

    out: List[Dict[str, Any]] = []

    for tick in ticks_in:
        # timestamp (alias handling)
        ts = _pick(tick, ["timestamp", "time", "t", "Epoch", "epoch"], None)
        if ts is None:
            raise ValueError("Tick missing timestamp/time")

        # vehicles
        veh_in = _pick(tick, ["vehicles", "vehicleStates", "sats", "satellites"], []) or []
        vehicles = []
        for v in veh_in:
            vid = _pick(v, ["id", "name", "sat_id", "objectName"], None)
            if vid is None:
                continue
            pos_km = _vec3(v, ["pos_km", "position_km", "position", "r_km", "r"], default=(0,0,0))
            vel_km_s = _vec3(v, ["vel_km_s", "velocity_km_s", "velocity", "v_km_s", "v"], default=(0,0,0))
            a_km = _as_float(_pick(v, ["a_km", "sma_km", "semi_major_axis_km", "a"], 0.0))
            ecc = _as_float(_pick(v, ["ecc", "e", "eccentricity"], 0.0))
            inc_deg = _as_float(_pick(v, ["inc_deg", "i_deg", "inclination_deg", "inc"], 0.0))

            vehicles.append({
                "id": str(vid),
                "pos_km": pos_km,
                "vel_km_s": vel_km_s,
                "a_km": a_km,
                "ecc": ecc,
                "inc_deg": inc_deg,
            })

        # contacts
        con_in = _pick(tick, ["contacts", "access", "links", "edges"], []) or []
        contacts = []
        for c in con_in:
            a = _pick(c, ["a", "from", "tx", "src", "satA", "sat_a"], None)
            b = _pick(c, ["b", "to", "rx", "dst", "satB", "sat_b"], None)
            if a is None or b is None:
                continue

            # Common STK-ish aliases: Range, RangeRate, Doppler, SNR, Elevation, Azimuth, LOS
            distance_km = _as_float(_pick(c, ["distance_km", "range_km", "Range_km", "rangeKm", "range"], 0.0))
            range_rate_km_s = _as_float(_pick(c, ["range_rate_km_s", "rangeRate_km_s", "RangeRate_km_s", "rangeRate"], 0.0))
            delay_s = _as_float(_pick(c, ["delay_s", "lightTime_s", "LightTime_s", "delay"], 0.0))
            doppler_hz = _as_float(_pick(c, ["doppler_hz", "Doppler_Hz", "doppler"], 0.0))
            snr_dB = _as_float(_pick(c, ["snr_dB", "SNR_dB", "snrDb", "SNR"], 0.0))

            elevation_a_deg = _as_float(_pick(c, ["elevation_a_deg", "el_a_deg", "ElevationA_deg", "tx_elevation_deg"], 0.0))
            elevation_b_deg = _as_float(_pick(c, ["elevation_b_deg", "el_b_deg", "ElevationB_deg", "rx_elevation_deg"], 0.0))
            azimuth_a_deg = _as_float(_pick(c, ["azimuth_a_deg", "az_a_deg", "AzimuthA_deg", "tx_azimuth_deg"], 0.0))
            azimuth_b_deg = _as_float(_pick(c, ["azimuth_b_deg", "az_b_deg", "AzimuthB_deg", "rx_azimuth_deg"], 0.0))

            los = _as_bool(_pick(c, ["los", "LOS", "line_of_sight"], True), True)
            up = _as_bool(_pick(c, ["up", "Up", "access", "Access", "connected"], los), los)

            traffic_load_a = _as_float(_pick(c, ["traffic_load_a", "trafficA", "load_a"], 0.0))
            traffic_load_b = _as_float(_pick(c, ["traffic_load_b", "trafficB", "load_b"], 0.0))

            contacts.append({
                "a": str(a),
                "b": str(b),
                "distance_km": distance_km,
                "range_rate_km_s": range_rate_km_s,
                "delay_s": delay_s,
                "doppler_hz": doppler_hz,
                "snr_dB": snr_dB,
                "elevation_a_deg": elevation_a_deg,
                "elevation_b_deg": elevation_b_deg,
                "azimuth_a_deg": azimuth_a_deg,
                "azimuth_b_deg": azimuth_b_deg,
                "los": bool(los),
                "up": bool(up),
                "traffic_load_a": traffic_load_a,
                "traffic_load_b": traffic_load_b,
                "time_to_next_down_s": 0.0,  # fill later
            })

        out.append({
            "timestamp": ts,
            "vehicles": vehicles,
            "contacts": contacts,
        })

    # Enforce / recompute time_to_next_down_s for all contacts
    compute_time_to_next_down(out)
    return out


def validate_oef(oef: List[Dict[str, Any]]) -> None:
    if not isinstance(oef, list) or not oef:
        raise ValueError("OEF must be a non-empty list")
    for i, tick in enumerate(oef):
        if "timestamp" not in tick or "vehicles" not in tick or "contacts" not in tick:
            raise ValueError(f"Tick {i} missing required keys")
        for v in tick["vehicles"]:
            missing = CANON_VEHICLE_KEYS - set(v.keys())
            if missing:
                raise ValueError(f"Tick {i} vehicle {v.get('id')} missing {missing}")
        for c in tick["contacts"]:
            missing = CANON_CONTACT_KEYS - set(c.keys())
            if missing:
                raise ValueError(f"Tick {i} contact {c.get('a')}-{c.get('b')} missing {missing}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True, help="Input STK-export JSON")
    p.add_argument("--out", dest="out", required=True, help="Output canonical OEF JSON")
    args = p.parse_args()

    with open(args.inp, "r") as f:
        stk = json.load(f)

    oef = normalize_stk_json_to_oef(stk)
    validate_oef(oef)

    with open(args.out, "w") as f:
        json.dump(oef, f, indent=2)

    print(f"[OK] Wrote canonical OEF: {args.out} (ticks={len(oef)})")
