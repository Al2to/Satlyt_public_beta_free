# quick_test_5sat.py
from astropy.time import Time
from poliastro.bodies import Earth
from poliastro.twobody import Orbit
import astropy.units as u
from poliastro_dynamics import generate_contacts  # your function
import json, math


def same_plane_5sat(alt_km=500, inc_deg=53, base_raan_deg=0, epoch=Time("2025-10-18T12:00:00")):
    """
    Create 5 sats in one orbital plane spaced evenly by true anomaly.
    Uses Orbit.from_classical to set nu explicitly.
    """
    sat_def = {}
    n = 5
    a = (Earth.R.to(u.km).value + alt_km) * u.km
    ecc = 0.0 * u.one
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

# Choose cluster or even
def make_cluster():
    return same_plane_cluster_5sat(alt_km=500, inc_deg=53, base_raan_deg=0, epoch=Time("2025-10-18T12:00:00"))

def make_even():
    # use original even spacing if you still have that function
    return same_plane_5sat(alt_km=500, inc_deg=53, base_raan_deg=0, epoch=Time("2025-10-18T12:00:00"))

sats = make_cluster()   # or make_even()
ticks = generate_contacts(sats, start_iso="2025-10-18T12:00:00", duration_s=600, step_s=5, contact_cutoff_km=1500.0)
with open("contacts_test.json","w") as f:
    json.dump(ticks, f, indent=2)

# quick analyzer
total = len(ticks)
pair_counts = {}
for t in ticks:
    for c in t.get("contacts", []):
        if c.get("up"):
            p = tuple(sorted([c["a"], c["b"]]))
            pair_counts[p] = pair_counts.get(p,0) + 1
print("uptime fractions:")
for p, cnt in pair_counts.items():
    print(p, cnt, "/", total, f"({100.0*cnt/total:.1f}%)")