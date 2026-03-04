"""
stk_export_with_collections.py

Extends stk_test.py by also discovering satellites referenced inside
scenario collections (e.g., Constellations / Collections / SatelliteCollections).

What it does:
1) Starts STK Engine, loads your scenario
2) Finds Satellites under the scenario
3) Finds collection-like objects under the scenario, then expands their members
4) Combines all satellites (scenario + collection members) and de-dupes
5) Computes directed access Tx_i -> Rx_j for all i != j (only if tx exists on i and rx exists on j)
6) Exports per-link, per-tick JSON records (same schema as stk_test.py)
"""

from ansys.stk.core.stkengine import STKEngine
import json
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple, Iterable


# -----------------------------
# CONFIG
# -----------------------------
# TODO: Change SCENARIO_PATH based on where you store your scenario
# SCENARIO_PATH = r"C:\Users\ben10\Documents\STK_ODTK 13\Scenario2\SpaceSim.sc"
SCENARIO_PATH = r"C:\Users\ben10\Documents\STK_ODTK 13\Berkeley_Capstone\SpaceSim.sc"
STEP_S = 5.0
OUT_JSON = "stk_all_pairs_trace_with_collections.json"
C_KM_S = 299792.458

# Scenario child class names that can hold collections of object members.
COLLECTION_CLASS_NAMES = {"Constellation", "Collection", "SatelliteCollection"}
DEBUG_COLLECTIONS = True

# Optional name-pattern expansion when subsets are opaque.
# Example name format from teammate: Shell_1_P[01]_S[01]
# Add more patterns if needed; set to [] to disable.
SAT_NAME_PATTERNS = [
    "Shell_1_P{plane:02}_S{sat:02}",
    "Shell_1_P[{plane:02}]_S[{sat:02}]",
]
PLANE_RANGE = range(1, 11)  # 1..10
SAT_RANGE = range(1, 51)    # 1..50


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


def get_obj_path(obj) -> str:
    for attr in ("path", "Path"):
        try:
            val = getattr(obj, attr)
            if isinstance(val, str):
                return val
        except Exception:
            continue
    return f"{getattr(obj, 'class_name', None)}/{getattr(obj, 'instance_name', None)}"


def satellite_name_from_path(path: str) -> Optional[str]:
    # Extract "Satellite/<name>/" segment from a path string.
    token = "/Satellite/"
    idx = path.find(token)
    if idx == -1:
        return None
    tail = path[idx + len(token):]
    name = tail.split("/", 1)[0]
    return name or None


def _as_path_string(item) -> Optional[str]:
    if isinstance(item, str):
        return item
    for attr in ("path", "Path", "file_path", "FilePath", "file_name", "FileName", "filename", "Filename"):
        try:
            val = getattr(item, attr)
            if isinstance(val, str):
                return val
        except Exception:
            continue
    return None


def iter_subset_object_files(root, subset) -> Iterable[Any]:
    """
    Attempt to expand a Subset via object_files (if it exposes member paths).
    """
    try:
        of = subset.object_files
    except Exception:
        return

    if DEBUG_COLLECTIONS:
        try:
            print(f"[COLL]  Subset object_files type={type(of)} attrs={list(dir(of))[:30]}")
        except Exception:
            pass

    # COM collection style
    try:
        count = of.count
        if count == 0:
            return
        for i in range(count):
            item = of.item(i)
            path = _as_path_string(item)
            if path:
                yield path
        return
    except Exception:
        pass

    # Iterable style
    try:
        for item in list(of):
            path = _as_path_string(item)
            if path:
                yield path
        return
    except Exception:
        return


def iter_collection_members(root, coll, sats_by_name: Dict[str, Any]) -> Iterable[Any]:
    """
    Best-effort expansion for collection-like objects.
    Tries common member containers; falls back to empty if not supported.
    """
    if DEBUG_COLLECTIONS:
        print(f"[COLL] {coll.instance_name} class={coll.class_name}")
    attr_candidates = (
        "objects", "Objects",
        "object_list", "ObjectList",
        "object_paths", "ObjectPaths",
        "members", "Members",
        "items", "Items",
        "children", "Children",
    )
    for attr in attr_candidates:
        try:
            container = getattr(coll, attr)
        except Exception:
            continue

        # COM collections usually expose .count and .item(i)
        try:
            count = container.count
            if count == 0:
                continue
            for i in range(count):
                item = container.item(i)
                if isinstance(item, str):
                    # string path -> try resolving
                    sat_name = satellite_name_from_path(item)
                    if sat_name and sat_name in sats_by_name:
                        if DEBUG_COLLECTIONS:
                            print(f"[COLL]  via {attr}: {item} -> Satellite/{sat_name}")
                        yield sats_by_name[sat_name]
                        continue
                    try:
                        item = root.get_object_from_path(item)
                    except Exception:
                        continue
                if DEBUG_COLLECTIONS:
                    print(f"[COLL]  via {attr}: {get_obj_path(item)} class={getattr(item, 'class_name', None)}")
                # If it's a Subset, recurse to expand its members
                if getattr(item, "class_name", None) == "Subset":
                    # Try expanding Subset via object_files (if any)
                    for p in iter_subset_object_files(root, item):
                        sat_name = satellite_name_from_path(p.replace("\\", "/"))
                        if sat_name and sat_name in sats_by_name:
                            yield sats_by_name[sat_name]
                        else:
                            try:
                                obj = root.get_object_from_path(p)
                                yield obj
                            except Exception:
                                continue
                    yield from iter_collection_members(root, item, sats_by_name)
                    continue
                # If it's a Receiver/Transmitter (or similar), resolve parent satellite by path
                path = get_obj_path(item)
                sat_name = satellite_name_from_path(path)
                if sat_name and sat_name in sats_by_name:
                    yield sats_by_name[sat_name]
                    continue
                yield item
            return
        except Exception:
            pass

        # Python iterable fallback
        try:
            items = list(container)
            if not items:
                continue
            for item in items:
                if isinstance(item, str):
                    sat_name = satellite_name_from_path(item)
                    if sat_name and sat_name in sats_by_name:
                        if DEBUG_COLLECTIONS:
                            print(f"[COLL]  via {attr}: {item} -> Satellite/{sat_name}")
                        yield sats_by_name[sat_name]
                        continue
                    try:
                        item = root.get_object_from_path(item)
                    except Exception:
                        continue
                if DEBUG_COLLECTIONS:
                    print(f"[COLL]  via {attr}: {get_obj_path(item)} class={getattr(item, 'class_name', None)}")
                if getattr(item, "class_name", None) == "Subset":
                    for p in iter_subset_object_files(root, item):
                        sat_name = satellite_name_from_path(p.replace("\\", "/"))
                        if sat_name and sat_name in sats_by_name:
                            yield sats_by_name[sat_name]
                        else:
                            try:
                                obj = root.get_object_from_path(p)
                                yield obj
                            except Exception:
                                continue
                    yield from iter_collection_members(root, item, sats_by_name)
                    continue
                path = get_obj_path(item)
                sat_name = satellite_name_from_path(path)
                if sat_name and sat_name in sats_by_name:
                    yield sats_by_name[sat_name]
                    continue
                yield item
            return
        except Exception:
            continue

    if DEBUG_COLLECTIONS and getattr(coll, "class_name", None) == "Subset":
        # Help identify subset member properties without dumping everything.
        names = [n for n in dir(coll) if "object" in n.lower() or "member" in n.lower()]
        print(f"[COLL]  Subset member attrs: {names[:40]}")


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
    comm_fields = ["Time", "EIRP", "g/T", "C/No", "Bandwidth", "C/N", "Eb/No", "BER"]
    res_comm = comm_ps.execute_elements(sc_start, sc_stop, step_s, comm_fields)

    eirp = get_vals_safe(res_comm, "EIRP")
    gt = get_vals_safe(res_comm, "g/T")
    cno = get_vals_safe(res_comm, "C/No")
    bw = get_vals_safe(res_comm, "Bandwidth")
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


def discover_sats_and_collections(root, sc):
    sats = []
    collections = []
    for i in range(sc.children.count):
        o = sc.children.item(i)
        if o.class_name == "Satellite":
            sats.append(o)
        if o.class_name in COLLECTION_CLASS_NAMES:
            collections.append(o)
    return sats, collections


def _connect_result_to_list(res) -> List[str]:
    # IAgExecCmdResult typically has .count and .item(i)
    try:
        return [res.item(i) for i in range(res.count)]
    except Exception:
        pass
    # Some wrappers return list-like
    try:
        return list(res)
    except Exception:
        return []


def _split_connect_names(items: List[str]) -> List[str]:
    # Some Connect commands return a single string with '*' separators.
    out: List[str] = []
    for item in items:
        if isinstance(item, str) and "*" in item:
            parts = [p for p in item.split("*") if p]
            out.extend(parts)
        else:
            out.append(item)
    return out


def _scenario_connect_path(sc) -> str:
    # Prefer a full Connect path if available; fall back to instance name.
    for attr in ("path", "Path"):
        try:
            val = getattr(sc, attr)
            if isinstance(val, str):
                # Convert "Scenario/SpaceSim" to "/Application/STK/Scenario/SpaceSim"
                if val.startswith("Scenario/"):
                    return "/Application/STK/" + val
                return val
        except Exception:
            continue
    return f"/Application/STK/Scenario/{sc.instance_name}"


def list_satellite_names_via_connect(root, sc) -> List[str]:
    sc_path = _scenario_connect_path(sc)
    cmds = [
        "AllInstanceNames * Satellite",
        "AllInstanceNames / * Satellite",
        f"AllInstanceNames {sc_path} Satellite",
        f"AllInstanceNames {sc_path} * Satellite",
        "AllObjectNames * Satellite",
        "AllObjectNames / * Satellite",
        f"AllObjectNames {sc_path} Satellite",
        f"AllObjectNames {sc_path} * Satellite",
    ]
    for cmd in cmds:
        try:
            res = root.execute_command(cmd)
        except Exception:
            try:
                res = root.ExecuteCommand(cmd)
            except Exception:
                continue
        names = _split_connect_names(_connect_result_to_list(res))
        if names:
            preview = names[:10]
            suffix = "" if len(names) <= 10 else " ..."
            print(f"[CONNECT] {cmd} -> {len(names)} names: {preview}{suffix}")
            # Extract Satellite instance names from any full object paths.
            sat_names: List[str] = []
            for n in names:
                if not isinstance(n, str):
                    continue
                sat = satellite_name_from_path(n.replace("\\", "/"))
                if sat:
                    sat_names.append(sat)
            if sat_names:
                return sorted(set(sat_names))
            return names
    print("[CONNECT] No satellite names returned from Connect commands.")
    return []


def list_satellite_names_via_object_paths(root, sc) -> List[str]:
    sc_path = _scenario_connect_path(sc)
    cmds = [
        f"AllObjectPaths {sc_path}",
        f"AllObjectPaths {sc_path} *",
        "AllObjectPaths /",
    ]
    for cmd in cmds:
        try:
            res = root.execute_command(cmd)
        except Exception:
            try:
                res = root.ExecuteCommand(cmd)
            except Exception:
                continue
        paths = _split_connect_names(_connect_result_to_list(res))
        if not paths:
            continue
        sat_names: List[str] = []
        for p in paths:
            if not isinstance(p, str):
                continue
            sat = satellite_name_from_path(p.replace("\\", "/"))
            if sat:
                sat_names.append(sat)
        sat_names = sorted(set(sat_names))
        if sat_names:
            preview = sat_names[:10]
            suffix = "" if len(sat_names) <= 10 else " ..."
            print(f"[CONNECT] {cmd} -> {len(sat_names)} satellite names: {preview}{suffix}")
            return sat_names
        print(f"[CONNECT] {cmd} -> 0 satellite paths")
    print("[CONNECT] No satellite paths returned from AllObjectPaths.")
    return []


def list_satellite_names_via_patterns(root) -> List[str]:
    if not SAT_NAME_PATTERNS:
        return []
    found: List[str] = []
    for pattern in SAT_NAME_PATTERNS:
        matched = 0
        for p in PLANE_RANGE:
            for s in SAT_RANGE:
                try:
                    name = pattern.format(plane=p, sat=s)
                except Exception:
                    continue
                try:
                    root.get_object_from_path(f"Satellite/{name}")
                except Exception:
                    continue
                found.append(name)
                matched += 1
        if matched:
            print(f"[PATTERN] {pattern} -> {matched} satellites found")
    return sorted(set(found))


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

    # 1) Auto-discover satellites and collections
    sats, collections = discover_sats_and_collections(root, sc)
    print("Satellites found (scenario):", [s.instance_name for s in sats])
    print("Collections found:", [c.instance_name for c in collections])

    # 2) Expand collection members and merge satellites
    sats_by_name: Dict[str, Any] = {s.instance_name: s for s in sats}
    sat_by_path: Dict[str, Any] = {get_obj_path(s): s for s in sats}

    # 2a) Try Connect commands to list all satellites in the scenario (helps when subsets are opaque)
    extra_names = list_satellite_names_via_connect(root, sc)
    if not extra_names:
        extra_names = list_satellite_names_via_object_paths(root, sc)
    if not extra_names:
        extra_names = list_satellite_names_via_patterns(root)
    for name in extra_names:
        if name in sats_by_name:
            continue
        try:
            sat = root.get_object_from_path(f"Satellite/{name}")
            sats_by_name[name] = sat
            sat_by_path[get_obj_path(sat)] = sat
        except Exception:
            continue

    for coll in collections:
        for member in iter_collection_members(root, coll, sats_by_name):
            if getattr(member, "class_name", None) == "Satellite":
                sat_by_path[get_obj_path(member)] = member

    sats = list(sat_by_path.values())
    print("Satellites found (scenario + collections):", [s.instance_name for s in sats])

    # 3) Auto-discover first Tx/Rx per satellite
    sat_map: Dict[str, Dict[str, Any]] = {}
    for s in sats:
        tx = first_child(s, "Transmitter")
        rx = first_child(s, "Receiver")
        sat_map[s.instance_name] = {"sat": s, "tx": tx, "rx": rx}
        print(f"{s.instance_name}: Tx={getattr(tx, 'instance_name', None)} Rx={getattr(rx, 'instance_name', None)}")

    # 4) Export all directed pairs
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
