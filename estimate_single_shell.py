"""
Estimate connectivity improvement with single-shell constellation.
"""
import numpy as np

def estimate_connectivity(num_satellites, altitude_km, comm_range_km, num_shells=1):
    """
    Rough estimate of expected average degree.

    Assumes uniform distribution in orbital planes.
    """
    # Orbital circumference at this altitude
    earth_radius = 6371.0
    orbital_radius = earth_radius + altitude_km
    orbital_circumference = 2 * np.pi * orbital_radius

    # Average angular spacing between satellites in same orbit
    sats_per_shell = num_satellites / num_shells
    planes_per_shell = max(1, int(np.sqrt(sats_per_shell)))
    sats_per_plane = int(sats_per_shell / planes_per_shell)

    # Angular spacing along orbit
    angular_spacing_rad = (2 * np.pi) / sats_per_plane
    arc_distance = orbital_radius * angular_spacing_rad

    # How many neighbors within comm range?
    # Simple estimate: count satellites within range in same plane + adjacent planes
    neighbors_same_plane = int(comm_range_km / arc_distance) * 2  # Both directions
    neighbors_adjacent_planes = int(comm_range_km / (orbital_circumference / planes_per_shell)) * 2

    avg_degree = neighbors_same_plane + neighbors_adjacent_planes

    # Multi-shell penalty
    if num_shells > 1:
        avg_degree = avg_degree * 0.3  # Only 30% of links work across shells

    return {
        'satellites': num_satellites,
        'altitude_km': altitude_km,
        'shells': num_shells,
        'comm_range_km': comm_range_km,
        'avg_degree': avg_degree,
        'planes_per_shell': planes_per_shell,
        'sats_per_plane': sats_per_plane,
        'estimated_success_rate': min(95, max(5, avg_degree * 8))  # Rough heuristic
    }

# Current setup
print("="*70)
print("CONNECTIVITY ESTIMATES")
print("="*70)

print("\n1. CURRENT SETUP (960 satellites, 4 shells, 2500km range):")
current = estimate_connectivity(960, 500, 2500, num_shells=4)
for k, v in current.items():
    print(f"   {k}: {v}")

print("\n2. SINGLE SHELL (1000 satellites, 1 shell, 2500km range):")
single_shell = estimate_connectivity(1000, 550, 2500, num_shells=1)
for k, v in single_shell.items():
    print(f"   {k}: {v}")

print("\n3. SINGLE SHELL + MORE SATS (2000 satellites, 1 shell, 2500km range):")
dense_single = estimate_connectivity(2000, 550, 2500, num_shells=1)
for k, v in dense_single.items():
    print(f"   {k}: {v}")

print("\n4. CURRENT + LARGER RANGE (960 satellites, 4 shells, 3500km range):")
larger_range = estimate_connectivity(960, 500, 3500, num_shells=4)
for k, v in larger_range.items():
    print(f"   {k}: {v}")

print("\n" + "="*70)
print("RECOMMENDATION:")
print("="*70)
print("→ Use OPTION 2 (single shell, 1000 sats) for 6-8x improvement!")
print("→ Or OPTION 3 (single shell, 2000 sats) for 10-12x improvement!")
print("→ OPTION 4 (larger range) helps but not as much as single shell")
