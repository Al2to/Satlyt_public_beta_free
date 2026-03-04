# make_5sat_contacts.py
import json
from astropy import units as u
from astropy.time import Time
from poliastro.twobody import Orbit
from poliastro.bodies import Earth

from poliastro_dynamics import generate_contacts  # reuse your function


# --------- PARAMETERS YOU CAN TUNE ----------
start_iso = "2025-10-18T12:00:00"
duration_s = 72000           # seconds; increase for longer runs
step_s = 30                  # seconds; tick every 5 seconds (1s for more precision)
# contact_cutoff_km = 3000.0  # original
contact_cutoff_km_short = 1500.0   # shorter range for more realistic ISLs
contact_cutoff_km_dense = 3500.0   # larger range for higher connectivity
# -------------------------------------------

def same_plane_5sat(alt_km=500, inc_deg=53, base_raan_deg=0, epoch=Time("2025-10-18T12:00:00")):
    """
    Create 5 sats in one orbital plane spaced evenly by true anomaly.
    Uses Orbit.from_classical to set nu explicitly.
    """
    sat_def = {}
    n = 5
    a = (Earth.R.to(u.km).value + alt_km) * u.km
    ecc = 0.0 * u.one
    #inc = inc_deg * u.deg
    inc = inc_deg * u.deg
    argp = 0.0 * u.deg  # argument of perigee (irrelevant for circular)
    for i in range(n):
        nu_deg = (360.0 / n) * i
        raan = base_raan_deg * u.deg
        name = f"sat-{i+1:02d}"
        sat_def[name] = Orbit.from_classical(
            Earth,
            a,
            ecc,
            inc,
            raan,
            argp,
            nu_deg * u.deg,
            epoch=epoch
        )
    return sat_def

def multi_plane_5sat(alt_km=500, inc_deg=53, base_raan_deg=0, epoch=Time("2025-10-18T12:00:00")):
    """
    Create 5 sats spread across several RAANs (multi-plane).
    Uses Orbit.from_classical to set nu and RAAN offsets.
    """
    sat_def = {}
    a = (Earth.R.to(u.km).value + alt_km) * u.km
    ecc = 0.0 * u.one
    inc = inc_deg * u.deg
    argp = 0.0 * u.deg
    # RAAN offsets chosen to create intermittent cross-plane links
    raan_offsets = [0, 20, 40, 80, 160]  # degrees; tweak to control overlap
    for i, raan_off in enumerate(raan_offsets):
        nu_deg = (i * 15) % 360
        raan = (base_raan_deg + raan_off) * u.deg
        name = f"sat-{i+1:02d}"
        sat_def[name] = Orbit.from_classical(
            Earth,
            a,
            ecc,
            inc,
            raan,
            argp,
            nu_deg * u.deg,
            epoch=epoch
        )
    return sat_def

def intermittent_5sat(alt_km=500, epoch=Time("2025-10-18T12:00:00")):
    """
    Produces a 5-satellite constellation that generates *intermittent* links.
    - 3 satellites in Plane A (small phase offsets → sometimes clustered, sometimes stretched)
    - 1 satellite in Plane B (different RAAN → cross-plane pass events)
    - 1 retrograde satellite → high range-rate + short contact windows
    """
    sat_def = {}
    a = (Earth.R.to(u.km).value + alt_km) * u.km
    ecc = 0.0 * u.one
    argp = 0.0 * u.deg

    # -------- Plane A: 3 sats, same RAAN, different true anomalies --------
    incA = 53.0 * u.deg
    raanA = 0.0 * u.deg
    phase_offsets = [0, 12, 25]  # small but enough to vary contact schedule
    for i, nu_deg in enumerate(phase_offsets):
        sat_def[f"sat-A{i+1}"] = Orbit.from_classical(
            Earth, a, ecc, incA, raanA, argp, (nu_deg * u.deg), epoch=epoch
        )

    # -------- Plane B: 1 sat different RAAN --------
    incB = 53.0 * u.deg
    raanB = 40.0 * u.deg  # not too far → produces periodic cross-links
    sat_def["sat-B1"] = Orbit.from_classical(
        Earth, a, ecc, incB, raanB, argp, (180.0 * u.deg), epoch=epoch
    )

    # -------- Retrograde / Opposing Direction Sat --------
    incC = (180.0 - 53.0) * u.deg  # 127° retrograde-ish
    raanC = 20.0 * u.deg
    sat_def["sat-R1"] = Orbit.from_classical(
        Earth, a, ecc, incC, raanC, argp, (90.0 * u.deg), epoch=epoch
    )

    return sat_def

def same_plane_cluster_5sat(alt_km=500, inc_deg=53, base_raan_deg=0, epoch=Time("2025-10-18T12:00:00")):
    sat_def = {}
    a = (Earth.R.to(u.km).value + alt_km) * u.km
    ecc = 0.0 * u.one
    inc = inc_deg * u.deg
    argp = 0.0 * u.deg
    # small phase offsets to keep sats nearby
    phase_offsets = [0, 8, 16, 24, 32]   # degrees
    for i, nu_deg in enumerate(phase_offsets):
        name = f"sat-{i+1:02d}"
        raan = base_raan_deg * u.deg
        sat_def[name] = Orbit.from_classical(
            Earth, a, ecc, inc, raan, argp, (nu_deg * u.deg), epoch=epoch
        )
    return sat_def

def walker_delta_constellation(
    total_sats=72,
    planes=6,
    phasing=1,
    alt_km=550,
    inc_deg=53,
    base_raan_deg=0,
    epoch=Time("2025-10-18T12:00:00")
):
    """
    Walker Delta constellation generator.
    total_sats = P * S where P=planes, S=sats per plane
    phasing is the Walker F parameter (0..S-1)
    """
    if total_sats % planes != 0:
        raise ValueError("total_sats must be divisible by planes")
    sats_per_plane = total_sats // planes

    sat_def = {}
    a = (Earth.R.to(u.km).value + alt_km) * u.km
    ecc = 0.0 * u.one
    inc = inc_deg * u.deg
    argp = 0.0 * u.deg

    for p in range(planes):
        raan = (base_raan_deg + (360.0 / planes) * p) * u.deg
        for s in range(sats_per_plane):
            nu_deg = (360.0 / sats_per_plane) * s + (360.0 / total_sats) * phasing * p
            name = f"sat-{(p * sats_per_plane + s + 1):03d}"
            sat_def[name] = Orbit.from_classical(
                Earth, a, ecc, inc, raan, argp, (nu_deg * u.deg), epoch=epoch
            )
    return sat_def

def walker_dense_constellation(
    total_sats=96,
    planes=8,
    phasing=2,
    alt_km=1200,
    inc_deg=53,
    base_raan_deg=0,
    epoch=Time("2025-10-18T12:00:00")
):
    """
    Denser Walker Delta variant aimed at higher neighbor counts.
    Uses more sats/planes + higher altitude to expand link footprint.
    """
    return walker_delta_constellation(
        total_sats=total_sats,
        planes=planes,
        phasing=phasing,
        alt_km=alt_km,
        inc_deg=inc_deg,
        base_raan_deg=base_raan_deg,
        epoch=epoch,
    )


if __name__ == "__main__":
    # Choose topology: same_plane, multi_plane, inter, walker, or walker_dense
    topology = "walker_dense"

    if topology == "same_plane":
        #sats = same_plane_5sat(alt_km=500, inc_deg=53)
        sats = same_plane_cluster_5sat(alt_km=500, inc_deg=53)
        
        cutoff = contact_cutoff_km_short
        out_file = "contacts_5sat_sameplane_1500km.json"
    elif topology == "multi_plane":
        sats = multi_plane_5sat(alt_km=500, inc_deg=53)
        cutoff = contact_cutoff_km_short
        out_file = "contacts_5sat_multiplane_1500km.json"
    elif topology == "walker":
        sats = walker_delta_constellation(
            total_sats=72,
            planes=6,
            phasing=1,
            alt_km=550,
            inc_deg=53
        )
        cutoff = contact_cutoff_km_short
        out_file = "contacts_walker_72sat_1500km.json"
    elif topology == "walker_dense":
        sats = walker_dense_constellation(
            total_sats=96,
            planes=8,
            phasing=2,
            alt_km=1200,
            inc_deg=53
        )
        cutoff = contact_cutoff_km_dense
        out_file = "contacts_walker_96sat_3500km.json"
    else:
        sats = intermittent_5sat(alt_km=500)
        cutoff = contact_cutoff_km_short
        out_file = "contacts_5sat_intermittent_1500km.json"

    print("Generating contacts:", out_file)
    ticks = generate_contacts(
        sats_def=sats,
        start_iso=start_iso,
        duration_s=duration_s,
        step_s=step_s,
        contact_cutoff_km=cutoff
    )
    with open(out_file, "w") as f:
        json.dump(ticks, f, indent=2)
    print("Wrote", out_file, "ticks:", len(ticks))
