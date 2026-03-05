"""
Generate a large-scale satellite routing dataset using poliastro for realistic orbital mechanics.

This script creates a dataset with:
- 1000 satellites in a custom mega-constellation (400-600km LEO)
- 10 episodes × 20 ticks = 200 time steps
- Realistic orbital positions using poliastro
- Synthetic load metrics (CPU, queue, service rate, health)
- Multi-factor cost oracle for labeling

Output format matches the demo_dataset.csv schema.
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Tuple, Dict
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Poliastro imports
from poliastro.bodies import Earth
from poliastro.twobody import Orbit
from astropy import units as u
from astropy.time import Time
import astropy.units as u

# Local imports
from core.config import REQUIRED_COLUMNS, COMM_RANGE_KM


class ConstellationGenerator:
    """Generate a custom mega-constellation using poliastro."""

    def __init__(
        self,
        num_satellites: int = 1000,
        altitude_range_km: Tuple[float, float] = (400.0, 600.0),
        num_shells: int = 4,
        num_planes: int = None,
        seed: int = 42
    ):
        """
        Initialize constellation generator.

        Args:
            num_satellites: Total number of satellites
            altitude_range_km: (min_altitude, max_altitude) in km
            num_shells: Number of distinct orbital shells
            num_planes: Explicit number of orbital planes per shell (overrides auto-calculation)
            seed: Random seed for reproducibility
        """
        self.num_satellites = num_satellites
        self.altitude_range_km = altitude_range_km
        self.num_shells = num_shells
        self.num_planes = num_planes
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self.satellite_ids = [f"sat-{i:04d}" for i in range(1, num_satellites + 1)]
        self.orbits: List[Orbit] = []

    def create_constellation(self) -> List[Orbit]:
        """
        Create constellation with distributed shells.

        Returns:
            List of poliastro Orbit objects
        """
        print(f"Creating constellation with {self.num_satellites} satellites...")

        # Define orbital shells
        altitudes = np.linspace(
            self.altitude_range_km[0],
            self.altitude_range_km[1],
            self.num_shells
        )

        # Define inclinations for diversity (polar to mid-latitude)
        inclinations = [53.0, 70.0, 87.5, 97.6]  # degrees

        satellites_per_shell = self.num_satellites // self.num_shells

        orbits = []
        sat_idx = 0

        for shell_idx, (altitude_km, inclination_deg) in enumerate(zip(altitudes, inclinations)):
            # Use explicit num_planes if provided, otherwise auto-calculate
            if self.num_planes is not None:
                num_planes = self.num_planes
            else:
                num_planes = max(6, int(np.sqrt(satellites_per_shell)))
            sats_per_plane = satellites_per_shell // num_planes

            # Distribute satellites across planes
            for plane_idx in range(num_planes):
                # RAAN (Right Ascension of Ascending Node) - distributes planes around equator
                raan_deg = (360.0 / num_planes) * plane_idx

                for sat_in_plane in range(sats_per_plane):
                    if sat_idx >= self.num_satellites:
                        break

                    # True anomaly - distributes satellites along orbit
                    true_anomaly_deg = (360.0 / sats_per_plane) * sat_in_plane

                    # Create circular orbit using poliastro
                    a = (Earth.R.to(u.km).value + altitude_km) * u.km  # Semi-major axis
                    ecc = 0.0 * u.one  # Circular orbit
                    inc = inclination_deg * u.deg
                    raan = raan_deg * u.deg
                    argp = 0.0 * u.deg  # Argument of periapsis (doesn't matter for circular)
                    nu = true_anomaly_deg * u.deg  # True anomaly

                    # Create orbit at epoch
                    epoch = Time("2026-01-01 00:00:00", scale="utc")
                    orbit = Orbit.from_classical(
                        Earth, a, ecc, inc, raan, argp, nu, epoch=epoch
                    )

                    orbits.append(orbit)
                    sat_idx += 1

                if sat_idx >= self.num_satellites:
                    break

            if sat_idx >= self.num_satellites:
                break

        print(f"Created {len(orbits)} orbits across {self.num_shells} shells")
        self.orbits = orbits

        # Update satellite_ids to match actual number of orbits created
        self.satellite_ids = [f"sat-{i:04d}" for i in range(1, len(orbits) + 1)]

        return orbits

    def get_positions_at_time(self, time_offset_seconds: float) -> np.ndarray:
        """
        Get satellite positions at a specific time.

        Args:
            time_offset_seconds: Seconds from epoch

        Returns:
            Array of shape (num_satellites, 3) with (x, y, z) in km
        """
        positions = []

        for orbit in self.orbits:
            # Propagate orbit to new time
            new_orbit = orbit.propagate(time_offset_seconds * u.s)

            # Get position in Earth-centered inertial frame
            r = new_orbit.r.to(u.km).value  # [x, y, z] in km
            positions.append(r)

        return np.array(positions)


class LoadMetricsGenerator:
    """Generate synthetic load and resource metrics."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)

    def generate_metrics(self, num_satellites: int) -> Dict[str, np.ndarray]:
        """
        Generate load metrics for all satellites.

        Returns:
            Dictionary with keys: cpu_load, compute_queue, service_rate, health_bad
        """
        # CPU load: 0.1 to 0.9 (log-normal distribution)
        cpu_load = np.clip(
            self.rng.lognormal(mean=-0.5, sigma=0.5, size=num_satellites),
            0.1, 0.9
        )

        # Compute queue: 1 to 30 tasks (Poisson-like)
        compute_queue = self.rng.gamma(shape=5.0, scale=2.0, size=num_satellites)
        compute_queue = np.clip(compute_queue, 1.0, 30.0)

        # Service rate: inversely related to CPU load with noise
        service_rate = 1.0 - 0.3 * cpu_load + self.rng.normal(0, 0.05, num_satellites)
        service_rate = np.clip(service_rate, 0.3, 0.99)

        # Health bad: 5% of satellites have issues
        health_bad = (self.rng.rand(num_satellites) < 0.05).astype(np.int8)

        return {
            "cpu_load": cpu_load.astype(np.float32),
            "compute_queue": compute_queue.astype(np.float32),
            "service_rate": service_rate.astype(np.float32),
            "health_bad": health_bad
        }


class NetworkMetricsCalculator:
    """Calculate network metrics from satellite positions."""

    SPEED_OF_LIGHT_KM_S = 299792.458  # km/s

    @staticmethod
    def calculate_distance(pos1: np.ndarray, pos2: np.ndarray) -> float:
        """Calculate Euclidean distance between two positions."""
        return np.linalg.norm(pos1 - pos2)

    @staticmethod
    def calculate_delay(distance_km: float, cpu_load: float = 0.0,
                       compute_queue: float = 0.0) -> float:
        """
        Calculate total packet delay including propagation, processing, and queuing.

        Args:
            distance_km: Distance between satellites
            cpu_load: CPU utilization of candidate satellite (0.0 to 1.0)
            compute_queue: Compute queue length at candidate satellite

        Returns:
            Total delay in seconds
        """
        # 1. Propagation delay: time for signal to travel through space
        propagation_delay = distance_km / NetworkMetricsCalculator.SPEED_OF_LIGHT_KM_S

        # 2. Processing delay: CPU processing time for packet
        # Base processing time: 0.1ms for idle CPU
        # Scales exponentially with CPU load (busy CPU = slower processing)
        # At 0% CPU: ~0.1ms, at 50% CPU: ~0.5ms, at 90% CPU: ~5ms
        base_processing_time_ms = 0.1
        cpu_factor = np.exp(4.0 * cpu_load)  # Exponential scaling
        processing_delay = (base_processing_time_ms * cpu_factor) / 1000.0  # Convert to seconds

        # 3. Queuing delay: time waiting in compute queue
        # Each item in queue adds ~0.5-2ms of delay
        # More queue items = more waiting time
        queue_delay_per_item = np.random.uniform(0.0005, 0.002)  # 0.5-2ms per queue item
        queuing_delay = compute_queue * queue_delay_per_item

        # 4. Random jitter (variance in processing)
        jitter = np.random.uniform(-0.0001, 0.0001)  # ±0.1ms random variation

        total_delay = propagation_delay + processing_delay + queuing_delay + jitter
        return max(total_delay, propagation_delay)  # Ensure never less than propagation

    @staticmethod
    def calculate_snr(distance_km: float) -> float:
        """
        Calculate SNR based on distance (simplified free-space path loss).

        SNR decreases with distance. Typical range: 10-25 dB for LEO inter-satellite links
        """
        # Free-space path loss model (adjusted for LEO distances)
        # For distances 100-1500km, we want SNR range of ~10-25 dB
        base_snr = 75.0  # dB (increased to account for LEO distances)
        path_loss = 20.0 * np.log10(max(distance_km, 100.0))  # Avoid log(0)

        # Add environmental variance (atmospheric effects, antenna pointing, etc.)
        environmental_noise = np.random.normal(0, 3.0)

        # Add random fading (multipath, scintillation)
        fading = np.random.uniform(-2.0, 1.0)

        snr = base_snr - path_loss + environmental_noise + fading
        return np.clip(snr, 8.0, 28.0)

    @staticmethod
    def is_visible(pos1: np.ndarray, pos2: np.ndarray, earth_radius_km: float = 6371.0) -> bool:
        """
        Check if two satellites have line-of-sight (no Earth blocking).

        Simplified check: if both are above horizon as seen from each other.
        """
        # Calculate distance
        distance = np.linalg.norm(pos1 - pos2)

        # If distance is too large (>5000 km), consider not visible for routing
        if distance > 5000.0:
            return False

        # Simplified visibility: check if line doesn't pass too close to Earth
        # This is a simplified version; full calculation would use Earth occultation
        r1 = np.linalg.norm(pos1)
        r2 = np.linalg.norm(pos2)

        # Both satellites should be above Earth surface
        if r1 <= earth_radius_km or r2 <= earth_radius_km:
            return False

        # Simple check: minimum distance of line segment to Earth center
        # Using formula for distance from point to line
        v = pos2 - pos1
        w = -pos1
        c1 = np.dot(w, v)
        if c1 <= 0:
            closest_dist = np.linalg.norm(pos1)
        else:
            c2 = np.dot(v, v)
            if c2 <= c1:
                closest_dist = np.linalg.norm(pos2)
            else:
                b = c1 / c2
                closest_point = pos1 + b * v
                closest_dist = np.linalg.norm(closest_point)

        # If line passes within Earth (with margin), not visible
        return closest_dist > earth_radius_km * 1.05


class RoutingScenarioGenerator:
    """Generate routing scenarios (src-dst-candidate triplets)."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)

    def generate_scenarios(
        self,
        satellite_ids: List[str],
        positions: np.ndarray,
        num_scenarios_per_tick: int = 50
    ) -> List[Tuple[str, str, List[str]]]:
        """
        Generate routing scenarios with src, dst, and candidate lists.

        When num_scenarios_per_tick == 0, uses exhaustive mode:
        every satellite enumerates all visible neighbors for a random destination.
        Otherwise, samples random src-dst pairs (legacy behaviour).

        Args:
            satellite_ids: List of satellite IDs
            positions: Array of shape (num_satellites, 3) with positions
            num_scenarios_per_tick: Number of src-dst pairs per tick (0 = exhaustive)

        Returns:
            List of (src, dst, candidates) tuples
        """
        num_sats = len(satellite_ids)

        if num_scenarios_per_tick == 0:
            return self._generate_exhaustive(satellite_ids, positions)

        scenarios = []

        # Generate random src-dst pairs
        for _ in range(num_scenarios_per_tick):
            # Select random source and destination
            src_idx, dst_idx = self.rng.choice(num_sats, size=2, replace=False)
            src = satellite_ids[src_idx]
            dst = satellite_ids[dst_idx]

            candidates = self._find_visible_candidates(
                satellite_ids, positions, src_idx, dst_idx
            )

            if len(candidates) > 0:
                scenarios.append((src, dst, candidates))

        return scenarios

    def _generate_exhaustive(
        self,
        satellite_ids: List[str],
        positions: np.ndarray,
    ) -> List[Tuple[str, str, List[str]]]:
        """
        Exhaustive mode: for each satellite, enumerate all visible neighbors
        paired with a few random destinations. Ensures full graph coverage.
        """
        num_sats = len(satellite_ids)
        scenarios = []
        dsts_per_src = max(3, num_sats // 50)  # ~3-4 destinations per source

        for src_idx in range(num_sats):
            # Pick a few random destinations for this source
            dst_choices = self.rng.choice(
                [i for i in range(num_sats) if i != src_idx],
                size=min(dsts_per_src, num_sats - 1),
                replace=False,
            )

            for dst_idx in dst_choices:
                candidates = self._find_visible_candidates(
                    satellite_ids, positions, src_idx, int(dst_idx)
                )
                if len(candidates) > 0:
                    scenarios.append((
                        satellite_ids[src_idx],
                        satellite_ids[int(dst_idx)],
                        candidates,
                    ))

        return scenarios

    def _find_visible_candidates(
        self,
        satellite_ids: List[str],
        positions: np.ndarray,
        src_idx: int,
        dst_idx: int,
    ) -> List[str]:
        """Find all visible candidates from source (within comm range, line-of-sight)."""
        num_sats = len(satellite_ids)
        src_pos = positions[src_idx]
        distances = np.linalg.norm(positions - src_pos, axis=1)

        candidate_mask = (
            (distances > 0) &
            (distances < COMM_RANGE_KM) &
            (np.arange(num_sats) != dst_idx)
        )

        candidate_indices = np.where(candidate_mask)[0]

        # Filter by line-of-sight
        visible_candidates = []
        for cand_idx in candidate_indices:
            if NetworkMetricsCalculator.is_visible(src_pos, positions[cand_idx]):
                visible_candidates.append(cand_idx)

        # Keep all visible candidates (no 20-cap for exhaustive coverage)
        return [satellite_ids[i] for i in visible_candidates]


class MultifactorCostOracle:
    """Label generator using multi-factor cost function."""

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.5,
        gamma: float = 1.0,
        kappa: float = 4.0,
        nonprogress_penalty: float = 0.8
    ):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.kappa = kappa
        self.nonprogress_penalty = nonprogress_penalty

    @staticmethod
    def _normalize(values: pd.Series, baseline: float = 0.0) -> pd.Series:
        span = max(values.max() - baseline, 1e-6)
        return (values - baseline) / span

    def label_candidates(self, candidates_df: pd.DataFrame) -> pd.DataFrame:
        """
        Label candidates based on normalized cost (lowest cost wins).
        """
        if len(candidates_df) == 0:
            candidates_df["label"] = []
            return candidates_df

        df = candidates_df.copy()
        df["makes_progress"] = (df["self_to_dst_km"] - df["cand_to_dst_km"]) > 0

        dist_norm = self._normalize(df["cand_to_dst_km"], df["cand_to_dst_km"].min())
        cpu_norm = df["cand_cpu_load"].clip(0.0, 1.0)
        queue_norm = self._normalize(df["cand_compute_queue"], 0.0)
        health_norm = df["cand_health_bad"].clip(0, 1)

        df["cost"] = (
            self.alpha * dist_norm +
            self.beta * cpu_norm +
            self.gamma * queue_norm +
            self.kappa * health_norm
        )

        df.loc[~df["makes_progress"], "cost"] += self.nonprogress_penalty

        df["label"] = 0
        best_idx = df["cost"].idxmin()
        df.loc[best_idx, "label"] = 1

        df = df.drop(columns=["makes_progress", "cost"])
        return df


def inject_resource_tradeoffs(
    candidates_df: pd.DataFrame,
    rng: np.random.RandomState,
    congest_prob: float = 0.65,
    relief_prob: float = 0.5
) -> pd.DataFrame:
    """Inject congestion so closest hops are not always best."""
    if len(candidates_df) <= 1:
        return candidates_df

    df = candidates_df.copy()

    if rng.rand() < congest_prob:
        top_k = max(1, int(len(df) * 0.4))
        congested = df.nsmallest(top_k, "cand_to_dst_km").index
        df.loc[congested, "cand_cpu_load"] = np.clip(
            df.loc[congested, "cand_cpu_load"] + rng.uniform(0.25, 0.45, size=len(congested)),
            0.0, 0.99
        )
        df.loc[congested, "cand_compute_queue"] = np.clip(
            df.loc[congested, "cand_compute_queue"] * rng.uniform(1.5, 2.5, size=len(congested)),
            1.0, 60.0
        )
        unhealthy_mask = rng.rand(len(congested)) < 0.4
        df.loc[congested[unhealthy_mask], "cand_health_bad"] = 1

    if rng.rand() < relief_prob:
        far_k = max(1, int(len(df) * 0.25))
        relieved = df.nlargest(far_k, "cand_to_dst_km").index
        df.loc[relieved, "cand_cpu_load"] = np.clip(
            df.loc[relieved, "cand_cpu_load"] * rng.uniform(0.3, 0.6, size=len(relieved)),
            0.05, 0.8
        )
        df.loc[relieved, "cand_compute_queue"] = np.clip(
            df.loc[relieved, "cand_compute_queue"] * rng.uniform(0.2, 0.6, size=len(relieved)),
            0.5, 20.0
        )
        df.loc[relieved, "cand_health_bad"] = 0

    return df


def generate_dataset(
    num_satellites: int = 1000,
    num_episodes: int = 10,
    num_ticks: int = 20,
    scenarios_per_tick: int = 50,
    output_path: Path = None,
    seed: int = 42,
    num_planes: int = None
):
    """
    Generate complete dataset.

    Args:
        num_satellites: Number of satellites in constellation
        num_episodes: Number of episodes
        num_ticks: Number of ticks per episode
        scenarios_per_tick: Number of routing scenarios per tick
        output_path: Where to save CSV
        seed: Random seed
    """
    print("=" * 80)
    print("LARGE-SCALE SATELLITE ROUTING DATASET GENERATOR")
    print("=" * 80)
    print(f"Configuration:")
    print(f"  - Satellites: {num_satellites}")
    print(f"  - Episodes: {num_episodes}")
    print(f"  - Ticks per episode: {num_ticks}")
    print(f"  - Scenarios per tick: {scenarios_per_tick}")
    print(f"  - Seed: {seed}")
    print(f"  - Estimated dataset size: ~{num_episodes * num_ticks * scenarios_per_tick * 10:,} rows")
    print()

    # Initialize generators
    # MODIFIED: Single-shell constellation for better routing connectivity
    # Original: altitude_range_km=(400.0, 600.0), num_shells=4
    constellation = ConstellationGenerator(
        num_satellites=num_satellites,
        altitude_range_km=(550.0, 550.0),  # Single altitude at 550km
        num_shells=1,                       # Single shell for dense connectivity
        num_planes=num_planes,
        seed=seed
    )

    load_gen = LoadMetricsGenerator(seed=seed + 1)
    scenario_gen = RoutingScenarioGenerator(seed=seed + 2)
    oracle = MultifactorCostOracle()
    tradeoff_rng = np.random.RandomState(seed + 3)

    # Create constellation
    orbits = constellation.create_constellation()
    satellite_ids = constellation.satellite_ids

    # Build dataset
    all_rows = []
    tick_duration_s = 60.0  # 1 minute per tick

    for episode in range(num_episodes):
        print(f"\nProcessing episode {episode + 1}/{num_episodes}...")

        # Randomize start time for each episode
        episode_start_offset = episode * 1000.0 + np.random.uniform(0, 500.0)

        for tick_idx in range(num_ticks):
            # Calculate time offset
            time_offset = episode_start_offset + tick_idx * tick_duration_s

            # Get satellite positions
            positions = constellation.get_positions_at_time(time_offset)

            # Generate load metrics
            load_metrics = load_gen.generate_metrics(num_satellites)

            # Generate routing scenarios
            scenarios = scenario_gen.generate_scenarios(
                satellite_ids, positions, scenarios_per_tick
            )

            # Process each scenario
            for src, dst, candidates in scenarios:
                src_idx = satellite_ids.index(src)
                dst_idx = satellite_ids.index(dst)

                src_pos = positions[src_idx]
                dst_pos = positions[dst_idx]
                self_to_dst_km = NetworkMetricsCalculator.calculate_distance(src_pos, dst_pos)

                # Get source load metrics
                self_cpu_load = load_metrics["cpu_load"][src_idx]
                self_compute_queue = load_metrics["compute_queue"][src_idx]
                self_service_rate = load_metrics["service_rate"][src_idx]
                self_health_bad = load_metrics["health_bad"][src_idx]

                # Process candidates
                candidate_rows = []
                for candidate in candidates:
                    cand_idx = satellite_ids.index(candidate)
                    cand_pos = positions[cand_idx]

                    # Calculate distances
                    cand_to_dst_km = NetworkMetricsCalculator.calculate_distance(cand_pos, dst_pos)
                    src_to_cand_km = NetworkMetricsCalculator.calculate_distance(src_pos, cand_pos)

                    # Get candidate load metrics (needed for delay calculation)
                    cand_cpu_load = load_metrics["cpu_load"][cand_idx]
                    cand_compute_queue = load_metrics["compute_queue"][cand_idx]
                    cand_service_rate = load_metrics["service_rate"][cand_idx]
                    cand_health_bad = load_metrics["health_bad"][cand_idx]

                    # Calculate network metrics (delay now includes CPU and queue effects)
                    delay_s = NetworkMetricsCalculator.calculate_delay(
                        src_to_cand_km,
                        cpu_load=cand_cpu_load,
                        compute_queue=cand_compute_queue
                    )
                    snr_dB = NetworkMetricsCalculator.calculate_snr(src_to_cand_km)
                    time_to_next_down_s = np.random.uniform(50.0, 300.0)  # Simplified

                    candidate_rows.append({
                        "episode": episode,
                        "tick_idx": tick_idx,
                        "src": src,
                        "dst": dst,
                        "candidate": candidate,
                        "self_to_dst_km": self_to_dst_km,
                        "cand_to_dst_km": cand_to_dst_km,
                        "src_to_cand_km": src_to_cand_km,  # Add distance for validation
                        "delay_s": delay_s,
                        "snr_dB": snr_dB,
                        "time_to_next_down_s": time_to_next_down_s,
                        "self_cpu_load": self_cpu_load,
                        "self_compute_queue": self_compute_queue,
                        "self_service_rate": self_service_rate,
                        "self_health_bad": self_health_bad,
                        "cand_cpu_load": cand_cpu_load,
                        "cand_compute_queue": cand_compute_queue,
                        "cand_service_rate": cand_service_rate,
                        "cand_health_bad": cand_health_bad,
                    })

                # Label candidates using oracle
                if len(candidate_rows) > 0:
                    candidates_df = pd.DataFrame(candidate_rows)
                    candidates_df = inject_resource_tradeoffs(candidates_df, tradeoff_rng)
                    candidates_df = oracle.label_candidates(candidates_df)
                    all_rows.extend(candidates_df.to_dict("records"))

            if (tick_idx + 1) % 5 == 0:
                print(f"  Completed tick {tick_idx + 1}/{num_ticks} "
                      f"({len(all_rows):,} total rows so far)")

    # Create final DataFrame
    print(f"\nBuilding final DataFrame with {len(all_rows):,} rows...")
    df = pd.DataFrame(all_rows)

    # Ensure correct column order
    df = df[REQUIRED_COLUMNS]

    # Ensure correct dtypes
    df["episode"] = df["episode"].astype(np.int32)
    df["tick_idx"] = df["tick_idx"].astype(np.int32)
    df["label"] = df["label"].astype(np.int8)
    df["self_health_bad"] = df["self_health_bad"].astype(np.int8)
    df["cand_health_bad"] = df["cand_health_bad"].astype(np.int8)

    # Save to CSV
    if output_path is None:
        output_path = Path(__file__).parent.parent / "artifacts" / "large_dataset.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving to {output_path}...")
    df.to_csv(output_path, index=False)

    # Print statistics
    print("\n" + "=" * 80)
    print("DATASET GENERATION COMPLETE")
    print("=" * 80)
    print(f"Total rows: {len(df):,}")
    print(f"Unique satellites: {df['src'].nunique() + df['dst'].nunique()}")
    print(f"Episodes: {df['episode'].nunique()}")
    print(f"Ticks per episode: {df.groupby('episode')['tick_idx'].nunique().mean():.1f}")
    print(f"Positive labels: {df['label'].sum():,} ({100*df['label'].mean():.2f}%)")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"\nDataset saved to: {output_path}")
    print()

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Generate large-scale satellite routing dataset with poliastro"
    )
    parser.add_argument(
        "--satellites", type=int, default=1000,
        help="Number of satellites (default: 1000)"
    )
    parser.add_argument(
        "--num-planes", type=int, default=None,
        help="Number of orbital planes (default: auto-calculated)"
    )
    parser.add_argument(
        "--episodes", type=int, default=10,
        help="Number of episodes (default: 10)"
    )
    parser.add_argument(
        "--ticks", type=int, default=20,
        help="Number of ticks per episode (default: 20)"
    )
    parser.add_argument(
        "--scenarios", type=int, default=50,
        help="Number of routing scenarios per tick (default: 50)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output CSV path (default: artifacts/large_dataset.csv)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )

    args = parser.parse_args()

    output_path = Path(args.output) if args.output else None

    generate_dataset(
        num_satellites=args.satellites,
        num_episodes=args.episodes,
        num_ticks=args.ticks,
        scenarios_per_tick=args.scenarios,
        output_path=output_path,
        seed=args.seed,
        num_planes=args.num_planes
    )


if __name__ == "__main__":
    main()
