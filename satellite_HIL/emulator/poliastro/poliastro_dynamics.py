"""
poliastro_dynamics_full.py
Generates multi-satellite ephemeris + contact metrics for CEN.

Outputs: contacts_poliastro_full.json
Each tick: {
  "timestamp": ISO,
  "vehicles": [{"id": "...", "pos_km": [...], "vel_km_s": [...], "a":..., "e":..., ...}],
  "contacts": [{"a":"sat-01","b":"sat-02", "distance_km":..., "range_rate_km_s":..., "delay_s":...,
                "doppler_hz":..., "snr_dB":..., "elevation_a_deg":..., "elevation_b_deg":...,
                "azimuth_a_deg":..., "azimuth_b_deg":..., "los":bool, "up":bool,
                "time_to_next_down_s":..., "traffic_load_a":..., "traffic_load_b":... }, ...]
}
"""

import json
import numpy as np
from math import atan2, asin, degrees
from astropy import units as u
from astropy.time import Time, TimeDelta
from poliastro.bodies import Earth
from poliastro.twobody import Orbit
from poliastro.util import time_range


# constants
C_KM_S = 299792.458  # speed of light km/s
EARTH_RADIUS_KM = Earth.R.to(u.km).value
CARRIER_HZ = 2e9  # 2 GHz example for doppler calculations

def norm(vec):
    return np.linalg.norm(vec)

def los_check(r1, r2):
    """
    Line-of-sight check between two position vectors (km).
    Returns True if the straight line between r1 and r2 does NOT intersect Earth's sphere.
    Method: distance from Earth's center to the line segment < Earth radius => occluded.
    """
    p1 = np.array(r1)
    p2 = np.array(r2)
    v = p2 - p1
    # if identical (shouldn't happen)
    if np.allclose(v, 0):
        return True
    # compute distance from origin to line (infinite) then check projection falls within segment
    # closest approach t parameter:
    t = - np.dot(p1, v) / np.dot(v, v)
    # clamp to segment [0,1]
    t_clamped = max(0.0, min(1.0, t))
    closest = p1 + t_clamped * v
    d = norm(closest)
    return d > EARTH_RADIUS_KM  # True => line stays outside Earth => LOS

def elevation_from(r_self, r_other):
    """
    Elevation of other from self's local horizon approximation.
    elevation = 90deg - angle between vector_to_other and vector_from_self_to_Earth_center
    (vector from satellite to Earth's center is -r_self)
    """
    rel = np.array(r_other) - np.array(r_self)
    down = -np.array(r_self)  # points to Earth center from satellite
    # angle between rel and down:
    cosang = np.dot(rel, down) / (norm(rel)*norm(down) + 1e-12)
    # angle from down (nadir). Elevation above horizon = 90 - angle_from_nadir
    ang_from_nadir = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    elevation = 90.0 - ang_from_nadir
    return elevation

def doppler_shift(range_rate_km_s, carrier_hz=CARRIER_HZ):
    """
    Approximate doppler shift in Hz for given range rate (positive if increasing range).
    fd = - (v_rel / c) * f_c  (sign convention not critical)
    range_rate_km_s is scalar projection of relative velocity onto line-of-sight (km/s).
    """
    return -carrier_hz * (range_rate_km_s * 1000.0) / (C_KM_S * 1000.0)  # simplified, returns Hz

def snr_proxy(distance_km, tx_power_dbm=30.0, noise_floor_dbm=-100.0):
    """
    Very simple SNR proxy based on free-space path loss (FSPL).
    FSPL(dB) ~= 20*log10(d_km) + 20*log10(f_MHz) + 32.44
    We convert to SNR roughly: tx_power_dbm - fspl - noise_floor_dbm
    This is only a heuristic to get snr_dB for routing decisions.
    """
    f_mhz = CARRIER_HZ / 1e6
    if distance_km <= 0.001:
        distance_km = 0.001
    fspl_db = 20.0 * np.log10(distance_km) + 20.0 * np.log10(f_mhz) + 32.44
    snr_db = tx_power_dbm - fspl_db - noise_floor_dbm
    # clamp
    return float(np.clip(snr_db, -50.0, 60.0))

def azimuth_from(r_self, r_other):
    rel = np.array(r_other) - np.array(r_self)
    x, y, z = rel
    # Project into local horizontal plane
    # Assume local frame: z-up, x-east, y-north
    az = np.degrees(np.arctan2(x, y))
    return (az + 360) % 360

def compute_range_rate(r1, v1, r2, v2):
    """
    Range rate = derivative of range = ( (r2 - r1) dot (v2 - v1) ) / |r2 - r1|
    """
    rel_r = np.array(r2) - np.array(r1)
    rel_v = np.array(v2) - np.array(v1)
    dist = norm(rel_r)
    if dist < 1e-6:
        return 0.0
    return float(np.dot(rel_v, rel_r) / dist)

def generate_contacts(
    sats_def,
    start_iso="2025-01-01T00:00:00",
    duration_s=600,
    step_s=10,
    contact_cutoff_km=2500.0
):
    """
    sats_def: dict {id: orbit_object}
    generates ticks from start_iso for duration with step_s spacing.
    Returns list of ticks (dicts) ready for CEN load.
    """
    start = Time(start_iso)
    times = [start + TimeDelta(i * step_s, format='sec') for i in range(0, int(duration_s / step_s) + 1)]

    # Precompute ephemerides: dict id -> list of (r_km, v_km_s) per time
    eph = {sat_id: [] for sat_id in sats_def}
    for t in times:
        for sat_id, orbit in sats_def.items():
            rr, vv = orbit.propagate(t).rv()
            r = rr.to(u.km).value
            v = vv.to(u.km / u.s).value
            eph[sat_id].append( (r.tolist(), v.tolist()) )

    # Build ticks with vehicles and contacts
    ticks = []
    n_times = len(times)
    for ti, t in enumerate(times):
        vehicles = []
        for sat_id in sats_def:
            r, v = eph[sat_id][ti]
            # optional: include classical elements snapshot if desired
            orbit_obj = sats_def[sat_id]
            vehicles.append({
                "id": sat_id,
                "pos_km": [round(x,6) for x in r],
                "vel_km_s": [round(x,6) for x in v],
                "a_km": float(orbit_obj.a.to(u.km).value),
                "ecc": float(orbit_obj.ecc.value),
                "inc_deg": float(orbit_obj.inc.to(u.deg).value),
            })

        # contacts
        contacts = []
        for i, id1 in enumerate(list(sats_def.keys())):
            for j, id2 in enumerate(list(sats_def.keys())):
                if j <= i:
                    continue
                r1, v1 = eph[id1][ti]
                r2, v2 = eph[id2][ti]

                distance_km = float(norm(np.array(r2) - np.array(r1)))
                range_rate = compute_range_rate(r1, v1, r2, v2)
                delay_s = distance_km / C_KM_S
                fd_hz = doppler_shift(range_rate)
                LINK_BUDGET_OFFSET_DB = 50.0   # 40 dB antenna + 10 dB coding margin
                snr_db = snr_proxy(distance_km) + LINK_BUDGET_OFFSET_DB
                #snr_db = snr_proxy(distance_km)
                los = los_check(r1, r2)
                az_a = azimuth_from(r1, r2)
                az_b = azimuth_from(r2, r1)
                elev_a = elevation_from(r1, r2)
                elev_b = elevation_from(r2, r1)
                #MIN_ELEV = 10.0
                #up = (
                #    distance_km <= contact_cutoff_km
                #    and los
                #    and (elev_a > MIN_ELEV and elev_b > MIN_ELEV)
                #)
                MIN_ELEV = 3.0
                SNR_UP_THRESHOLD_DB = 0.0  # allow links with SNR >= 0 dB even if low elevation
                up = (
                    distance_km <= contact_cutoff_km
                    and los
                    and ( (elev_a > MIN_ELEV and elev_b > MIN_ELEV)
                        or (snr_db is not None and snr_db >= SNR_UP_THRESHOLD_DB) )
                )

                # placeholder traffic load (you can change to dynamic later)
                traffic_a = float(np.random.poisson(2))
                traffic_b = float(np.random.poisson(2))

                contacts.append({
                    "a": id1,
                    "b": id2,
                    "distance_km": round(distance_km, 3),
                    "range_rate_km_s": round(range_rate, 6),
                    "delay_s": round(delay_s, 6),
                    "doppler_hz": round(fd_hz, 3),
                    "snr_dB": round(snr_db, 3),
                    "elevation_a_deg": round(elev_a, 3),
                    "elevation_b_deg": round(elev_b, 3),
                    "azimuth_a_deg": round(az_a, 3),  # optional to add properly in a later iteration
                    "azimuth_b_deg": round(az_b, 3),
                    "los": bool(los),
                    "up": bool(up),
                    "traffic_load_a": traffic_a,
                    "traffic_load_b": traffic_b
                })

        # compute time_to_next_down for each contact by scanning future times quickly (simple bruteforce)
        # inexpensive because tick count is small; if large, optimize later
        # for c in contacts:
        #     id1 = c["a"]; id2 = c["b"]
        #     next_down = None
        #     for future_ti in range(ti+1, n_times):
        #         r1f, v1f = eph[id1][future_ti]
        #         r2f, v2f = eph[id2][future_ti]
        #         distf = float(norm(np.array(r2f) - np.array(r1f)))
        #         losf = los_check(r1f, r2f)
        #         elev_af = elevation_from(r1f, r2f)
        #         elev_bf = elevation_from(r2f, r1f)
        #         #up_future = (distance_km <= contact_cutoff_km) and los
        #         #if not up_future:
        #         #    next_down = ( (future_ti - ti) * (times[1]-times[0]).to_value('s') )
        #         #    break
        #         distance_future = norm(np.array(r2f) - np.array(r1f))
        #         up_future = (
        #             distance_future <= contact_cutoff_km
        #             and losf
        #             and elev_af > MIN_ELEV and elev_bf > MIN_ELEV
        #         )
        #     c["time_to_next_down_s"] = 0 if next_down is None else float(next_down)
        for c in contacts:
            id1, id2 = c["a"], c["b"]
            next_down = None

            for future_ti in range(ti+1, n_times):
                r1f, v1f = eph[id1][future_ti]
                r2f, v2f = eph[id2][future_ti]

                distance_future = norm(np.array(r2f) - np.array(r1f))
                losf = los_check(r1f, r2f)
                elev_af = elevation_from(r1f, r2f)
                elev_bf = elevation_from(r2f, r1f)

                snr_future = snr_proxy(distance_future) + LINK_BUDGET_OFFSET_DB  # if you compute SNR in future loop

                #up_future = (
                #    distance_future <= contact_cutoff_km
                #    and losf
                #    and elev_af > MIN_ELEV and elev_bf > MIN_ELEV
                #)
                up_future = (
                    distance_future <= contact_cutoff_km
                    and losf
                    and ( (elev_af > MIN_ELEV and elev_bf > MIN_ELEV)
                        or (snr_future >= SNR_UP_THRESHOLD_DB) )
                )

                if not up_future:
                    next_down = (future_ti - ti) * step_s
                    break

            c["time_to_next_down_s"] = float(next_down) if next_down is not None else 0

        ticks.append({
            "timestamp": t.isot,
            "vehicles": vehicles,
            "contacts": contacts
        })

    return ticks

if __name__ == "__main__":
    # Define sample satellites: you can replace with TLE-based or other orbits
    sat_def = {
        "sat-01": Orbit.circular(Earth, alt=475 * u.km, inc=53 * u.deg, raan=0*u.deg, epoch=Time("2025-10-01T00:00:00")),
        "sat-02": Orbit.circular(Earth, alt=475 * u.km, inc=53 * u.deg, raan=30*u.deg, epoch=Time("2025-10-01T00:00:00")),
        "sat-03": Orbit.circular(Earth, alt=475 * u.km, inc=53 * u.deg, raan=60*u.deg, epoch=Time("2025-10-01T00:00:00")),
    }

    ticks = generate_contacts(sat_def, start_iso="2025-10-18T12:00:00", duration_s=3600, step_s=10, contact_cutoff_km=3000.0)
    with open("contacts_poliastro_full.json", "w") as f:
        json.dump(ticks, f, indent=2)
    print("Wrote contacts_poliastro_full.json with", len(ticks), "ticks")
