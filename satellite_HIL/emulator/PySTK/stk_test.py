"""
stk_export_all_pairs_optionA.py

OPTION A: Auto-discover existing Satellites + their existing Tx/Rx (NO hardcoded object paths).

What it does:
1) Starts STK Engine, loads your scenario
2) Finds all Satellite objects under the scenario
3) For each satellite, finds the FIRST Transmitter and FIRST Receiver child (if present)
4) Computes directed access Tx_i -> Rx_j for all i != j (only if tx exists on i and rx exists on j)
5) Exports per-link, per-tick JSON records with:
   - dynamic up/down from Access Data intervals
   - AER: time, az, el, range
   - comm scalars from Parameter Set: Comm Link Information (the ones your API supports)
   - extra fields from Link Information if available (rcvd power/freq/flux)
   - bandwidth converted to kHz if it looks like MHz
6) Writes ONE JSON file containing all links (flat list of records)

Run:
  python stk_export_all_pairs_optionA.py

Notes:
- This assumes you've already created Tx/Rx objects in STK for each satellite (it doesn't create them).
- If a satellite has no Tx or no Rx, links involving that sat are skipped.
"""

from ansys.stk.core.stkengine import STKEngine
import json
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple


# -----------------------------
# CONFIG
# -----------------------------
#TODO: Change SCENARIO_PATH based on where you store your scenario
#SCENARIO_PATH = r"C:\Users\ben10\Documents\STK_ODTK 13\Scenario2\SpaceSim.sc"
SCENARIO_PATH = r"C:\Users\ben10\Documents\STK_ODTK 13\Berkeley_Capstone\SpaceSim.sc"
STEP_S = 5.0
OUT_JSON = "stk_all_pairs_trace3.json"
C_KM_S = 299792.458


# -----------------------------
# TIME PARSER (handles .000000000)
# -----------------------------
def parse_utcg(s: str) -> datetime:
    s = str(s).strip()
    if "." in s:
        head, frac = s.split(".", 1)
        frac_digits = "".join(ch for ch in frac if ch.isdigit())
        frac_digits = (frac_digits + "000000")[:6]  # microseconds
        s = f"{head}.{frac_digits}"
    return datetime.strptime(s, "%d %b %Y %H:%M:%S.%f")


# -----------------------------
# STK helper utilities
# -----------------------------
def find_children(obj, class_name: str):
    out = []
    for i in range(obj.children.count):
        c = obj.children.item(i)
        if c.class_name == class_name:
            out.append(c)
    return out


def first_child(obj, class_name: str):
    xs = find_children(obj, class_name)
    return xs[0] if xs else None


def safe_group(dp, preferred: str = "Default"):
    """Return dp.group.item(preferred) if possible; else first group; else dp."""
    if hasattr(dp, "group"):
        g = dp.group
        try:
            return g.item(preferred)
        except Exception:
            return g.item(0)
    return dp


def get_vals(res, name: str):
    return res.data_sets.get_data_set_by_name(name).get_values()


def get_vals_safe(res, name: str):
    try:
        return get_vals(res, name)
    except Exception:
        return None


def try_execute_interval(access_dp, start: str, stop: str):
    trials = [
        ["Start Time", "Stop Time"],
        ["Start Time (UTCG)", "Stop Time (UTCG)"],
        ["Start Time", "Stop Time", "Duration"],
        ["Start Time (UTCG)", "Stop Time (UTCG)", "Duration (sec)"],
    ]
    last_err = None
    for elems in trials:
        try:
            res = access_dp.execute_elements(start, stop, elems)
            return res, elems
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Access interval execute failed. Last error: {last_err}")


def list_dataset_names(res) -> List[str]:
    try:
        return [res.data_sets.item(i).name for i in range(res.data_sets.count)]
    except Exception:
        return []


def convert_bandwidth_to_khz(bw_value: Optional[float]) -> Optional[float]:
    """
    Your API sometimes returns Bandwidth ~32.0 while GUI shows 32000 kHz.
    Interpret <1000 as MHz and convert to kHz.
    """
    if bw_value is None:
        return None
    if 0 < bw_value < 1000:
        return bw_value * 1000.0
    return bw_value


# -----------------------------
# Export one directed link Tx(a)->Rx(b)
# -----------------------------
def export_link(access, sc_start: str, sc_stop: str, step_s: float,
                sat_a_name: str, sat_b_name: str) -> List[Dict[str, Any]]:
    """
    Returns dense per-tick records for this directed link.
    """
    access.compute_access()

    # ---- intervals -> dynamic up/down
    access_dp = access.data_providers.item("Access Data")
    res_int, used_int = try_execute_interval(access_dp, sc_start, sc_stop)
    start_key, stop_key = used_int[0], used_int[1]
    try:
        start_times = get_vals(res_int, start_key)
        stop_times = get_vals(res_int, stop_key)
    except Exception as e:
        ds_names = list_dataset_names(res_int)
        if not ds_names:
            print(f"[WARN] No access intervals for {sat_a_name}->{sat_b_name}; skipping link.")
            return []
        raise RuntimeError(
            f"Access interval datasets mismatch for {sat_a_name}->{sat_b_name}. "
            f"Expected: {used_int}, available: {ds_names}"
        ) from e

    intervals: List[Tuple[datetime, datetime]] = [(parse_utcg(s), parse_utcg(e)) for s, e in zip(start_times, stop_times)]

    def next_down(ts: datetime) -> Optional[datetime]:
        for s, e in intervals:
            if s <= ts <= e:
                return e
        return None

    def next_up(ts: datetime) -> Optional[datetime]:
        for s, _e in intervals:
            if ts < s:
                return s
        return None

    # ---- AER
    aer_dp = access.data_providers.item("AER Data").group.item("Default")
    res_aer = aer_dp.execute_elements(sc_start, sc_stop, step_s, ["Time", "Azimuth", "Elevation", "Range"])
    t = get_vals(res_aer, "Time")
    az = get_vals(res_aer, "Azimuth")
    el = get_vals(res_aer, "Elevation")
    rng = get_vals(res_aer, "Range")

    # numeric range-rate
    range_rate_km_s: List[Optional[float]] = [None] * len(rng)
    for i in range(len(rng) - 1):
        try:
            range_rate_km_s[i] = (float(rng[i + 1]) - float(rng[i])) / float(step_s)
        except Exception:
            range_rate_km_s[i] = None

    # ---- Comm scalars (Parameter Set: Comm Link Information)
    comm_ps = access.data_providers.item("Parameter Set: Comm Link Information").group.item("CommLinkInformation")
    # Based on your "Supported (exact)" list
    comm_fields = ["Time", "EIRP", "g/T", "C/No", "Bandwidth", "C/N", "Eb/No", "BER"]
    res_comm = comm_ps.execute_elements(sc_start, sc_stop, step_s, comm_fields)

    eirp = get_vals_safe(res_comm, "EIRP")
    gt = get_vals_safe(res_comm, "g/T")
    cno = get_vals_safe(res_comm, "C/No")      # units unclear -> store as cno_db
    bw = get_vals_safe(res_comm, "Bandwidth")  # unit ambiguous -> convert to kHz
    cn = get_vals_safe(res_comm, "C/N")
    ebno = get_vals_safe(res_comm, "Eb/No")
    ber = get_vals_safe(res_comm, "BER")

    # ---- Extra GUI-like fields (Link Information), if supported
    rcvd_iso_power_dbw = None
    rcvd_freq_ghz = None
    flux_dbw_m2 = None
    try:
        li = access.data_providers.item("Link Information")
        li = safe_group(li, "Default")
        # Attempt common names; if they don't exist in your build, these stay None
        res_li = li.execute_elements(sc_start, sc_stop, step_s, ["Time", "Rcvd. Iso. Power", "Rcvd. Frequency", "Flux Density"])
        rcvd_iso_power_dbw = get_vals_safe(res_li, "Rcvd. Iso. Power")
        rcvd_freq_ghz = get_vals_safe(res_li, "Rcvd. Frequency")
        flux_dbw_m2 = get_vals_safe(res_li, "Flux Density")
    except Exception:
        pass

    # ---- build dense records
    out: List[Dict[str, Any]] = []
    for i in range(len(t)):
        ts = parse_utcg(t[i])
        nd = next_down(ts)
        is_up = nd is not None
        nu = next_up(ts) if not is_up else None

        dist_km = float(rng[i])
        bw_khz = None
        if is_up and bw is not None and i < len(bw):
            bw_khz = convert_bandwidth_to_khz(float(bw[i]))

        rec: Dict[str, Any] = {
            "timestamp": ts.isoformat(),
            "a": sat_a_name,
            "b": sat_b_name,

            "up": is_up,
            "time_to_next_down_s": (nd - ts).total_seconds() if is_up else None,
            "time_to_next_up_s": (nu - ts).total_seconds() if nu is not None else None,

            "distance_km": dist_km,
            "delay_s": dist_km / C_KM_S,
            "range_rate_km_s": range_rate_km_s[i],
            "azimuth_deg": float(az[i]),
            "elevation_deg": float(el[i]),

            "ebno_db": float(ebno[i]) if (is_up and ebno is not None and i < len(ebno)) else None,
            "cno_db": float(cno[i]) if (is_up and cno is not None and i < len(cno)) else None,
            "cn_db": float(cn[i]) if (is_up and cn is not None and i < len(cn)) else None,
            "ber": float(ber[i]) if (is_up and ber is not None and i < len(ber)) else None,

            "eirp_dbw": float(eirp[i]) if (is_up and eirp is not None and i < len(eirp)) else None,
            "gt_dbk": float(gt[i]) if (is_up and gt is not None and i < len(gt)) else None,
            "bandwidth_khz": bw_khz,

            "rcvd_iso_power_dbw": float(rcvd_iso_power_dbw[i]) if (is_up and rcvd_iso_power_dbw is not None and i < len(rcvd_iso_power_dbw)) else None,
            "rcvd_freq_ghz": float(rcvd_freq_ghz[i]) if (is_up and rcvd_freq_ghz is not None and i < len(rcvd_freq_ghz)) else None,
            "flux_dbw_m2": float(flux_dbw_m2[i]) if (is_up and flux_dbw_m2 is not None and i < len(flux_dbw_m2)) else None,
        }
        out.append(rec)

    return out


# -----------------------------
# MAIN
# -----------------------------
def main():
    stk = STKEngine.start_application(no_graphics=False)
    root = stk.new_object_root()

    print("Connected to STK Engine")
    print("STK Version:", stk.version)

    root.load_scenario(SCENARIO_PATH)
    sc = root.current_scenario
    print("Scenario loaded:", sc.instance_name)
    print("Start:", sc.start_time)
    print("Stop :", sc.stop_time)

    # 1) Auto-discover satellites
    sats = []
    for i in range(sc.children.count):
        o = sc.children.item(i)
        if o.class_name == "Satellite":
            sats.append(o)
    print("Satellites found:", [s.instance_name for s in sats])

    # 2) Auto-discover first Tx/Rx per satellite
    sat_map: Dict[str, Dict[str, Any]] = {}
    for s in sats:
        tx = first_child(s, "Transmitter")
        rx = first_child(s, "Receiver")
        sat_map[s.instance_name] = {"sat": s, "tx": tx, "rx": rx}
        print(f"{s.instance_name}: Tx={getattr(tx, 'instance_name', None)} Rx={getattr(rx, 'instance_name', None)}")

    # 3) Export all directed pairs
    all_records: List[Dict[str, Any]] = []
    total_pairs = 0
    used_pairs = 0

    for a in sats:
        for b in sats:
            if a.instance_name == b.instance_name:
                continue
            total_pairs += 1

            tx = sat_map[a.instance_name]["tx"]
            rx = sat_map[b.instance_name]["rx"]
            if tx is None or rx is None:
                continue

            used_pairs += 1
            print(f"\n=== Exporting link {a.instance_name} -> {b.instance_name} ===")
            access = tx.get_access_to_object(rx)
            recs = export_link(access, sc.start_time, sc.stop_time, STEP_S, a.instance_name, b.instance_name)
            all_records.extend(recs)
            print(f"Link records: {len(recs)}")

    with open(OUT_JSON, "w") as f:
        json.dump(all_records, f, indent=2)

    print(f"\nWrote {OUT_JSON} with {len(all_records)} total records")
    print(f"Total directed pairs possible: {total_pairs}, exported: {used_pairs}")
    print("Note: pairs are skipped if the source sat has no Tx or the dest sat has no Rx.")


if __name__ == "__main__":
    main()
