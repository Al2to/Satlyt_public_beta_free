"""
Simulation-based router that generates candidates on-the-fly.

Unlike the data-driven Router, this builds routes step-by-step by:
1. Computing reachable satellites at each hop
2. Generating features for each candidate
3. Using the trained model to score candidates
4. Choosing the best next hop

This is closer to real-world usage where you don't have pre-computed paths.
"""
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
import logging
from dataclasses import dataclass

from core.config import COMM_RANGE_KM, EARTH_RADIUS_KM

logger = logging.getLogger(__name__)


@dataclass
class RouteResult:
    """Result of a routing attempt."""
    success: bool
    path: List[str]
    master_node: Optional[str]
    failure_reason: Optional[str]
    hop_data: pd.DataFrame

    def get_aggregates(self):
        """Calculate aggregate metrics from hop data."""
        if len(self.hop_data) == 0:
            return {
                'hop_count': 0,
                'total_delay_s': 0,
                'min_snr_dB': 0,
                'avg_snr_dB': 0,
                'max_cpu_load': 0,
                'avg_cpu_load': 0,
                'total_queue': 0,
                'progress_hops': 0,
                'any_health_bad': False
            }

        return {
            'hop_count': len(self.hop_data),
            'total_delay_s': self.hop_data['delay_s'].sum(),
            'min_snr_dB': self.hop_data['snr_dB'].min(),
            'avg_snr_dB': self.hop_data['snr_dB'].mean(),
            'max_cpu_load': self.hop_data['next_cpu_load'].max(),
            'avg_cpu_load': self.hop_data['next_cpu_load'].mean(),
            'total_queue': self.hop_data['next_compute_queue'].sum(),
            'progress_hops': (self.hop_data['progress'] == True).sum(),
            'any_health_bad': (self.hop_data['next_health_bad'] == 1).any()
        }


class SimulationRouter:
    """
    Simulation-based router that generates candidates on-the-fly.

    Works with any selector (baseline or learned model).
    """

    def __init__(self, selector, hop_cap: int = 10):
        """
        Initialize router.

        Args:
            selector: Selector with select_next_hop(candidates_df) method
            hop_cap: Maximum hops allowed
        """
        self.selector = selector
        self.hop_cap = hop_cap

    def route(
        self,
        satellite_positions: pd.DataFrame,
        load_metrics: pd.DataFrame,
        src: str,
        dst: str,
        tick_idx: int,
        episode: int
    ) -> RouteResult:
        """
        Compute route using simulation.

        Args:
            satellite_positions: DataFrame with columns [satellite, x, y, z]
            load_metrics: DataFrame with columns [satellite, cpu_load, compute_queue, service_rate, health_bad]
            src: Source satellite
            dst: Destination satellite
            tick_idx: Time tick
            episode: Episode number

        Returns:
            RouteResult with path and metrics
        """
        path = [src]
        hop_data_rows = []
        current = src

        # Get positions and metrics lookup
        pos_lookup = satellite_positions.set_index('satellite')[['x', 'y', 'z']].to_dict('index')
        metrics_lookup = load_metrics.set_index('satellite').to_dict('index')

        if src not in pos_lookup or dst not in pos_lookup:
            return RouteResult(
                success=False,
                path=path,
                master_node=None,
                failure_reason=f"Source or destination not found in satellite data",
                hop_data=pd.DataFrame()
            )

        # Get src and dst positions
        src_pos = np.array([pos_lookup[src]['x'], pos_lookup[src]['y'], pos_lookup[src]['z']])
        dst_pos = np.array([pos_lookup[dst]['x'], pos_lookup[dst]['y'], pos_lookup[dst]['z']])
        self_to_dst_km = self._distance(src_pos, dst_pos)

        for hop in range(self.hop_cap):
            if current == dst:
                # Reached destination
                return RouteResult(
                    success=True,
                    path=path,
                    master_node=path[1] if len(path) > 1 else None,
                    failure_reason=None,
                    hop_data=pd.DataFrame(hop_data_rows)
                )

            # Get current position
            curr_pos = np.array([pos_lookup[current]['x'], pos_lookup[current]['y'], pos_lookup[current]['z']])

            # Find reachable candidates
            candidates = self._find_reachable_candidates(
                current, dst, curr_pos, dst_pos, pos_lookup, metrics_lookup
            )

            if len(candidates) == 0:
                return RouteResult(
                    success=False,
                    path=path,
                    master_node=path[1] if len(path) > 1 else None,
                    failure_reason=f"No reachable candidates from {current} at hop {hop}",
                    hop_data=pd.DataFrame(hop_data_rows)
                )

            # Create candidates DataFrame with all required features
            candidates_df = pd.DataFrame(candidates)
            candidates_df['episode'] = episode
            candidates_df['tick_idx'] = tick_idx
            candidates_df['src'] = current
            candidates_df['dst'] = dst

            # Use selector to choose next hop
            try:
                selected_row = self.selector.select_candidate(candidates_df)
                selected_candidate = selected_row['candidate']
            except Exception as e:
                logger.error(f"Selector failed: {e}")
                return RouteResult(
                    success=False,
                    path=path,
                    master_node=path[1] if len(path) > 1 else None,
                    failure_reason=f"Selector error: {e}",
                    hop_data=pd.DataFrame(hop_data_rows)
                )

            if selected_candidate is None:
                return RouteResult(
                    success=False,
                    path=path,
                    master_node=path[1] if len(path) > 1 else None,
                    failure_reason=f"Selector returned None at hop {hop}",
                    hop_data=pd.DataFrame(hop_data_rows)
                )

            # Record hop data
            selected_row = candidates_df[candidates_df['candidate'] == selected_candidate].iloc[0]
            hop_data_rows.append({
                'hop': hop,
                'from': current,
                'to': selected_candidate,
                'distance_km': selected_row['src_to_cand_km'],
                'delay_s': selected_row['delay_s'],
                'snr_dB': selected_row['snr_dB'],
                'progress': selected_row['cand_to_dst_km'] < selected_row['self_to_dst_km'],
                'next_cpu_load': selected_row['cand_cpu_load'],
                'next_compute_queue': selected_row['cand_compute_queue'],
                'next_service_rate': selected_row['cand_service_rate'],
                'next_health_bad': selected_row['cand_health_bad']
            })

            # Move to next hop
            path.append(selected_candidate)
            current = selected_candidate

        # Hit hop limit
        return RouteResult(
            success=False,
            path=path,
            master_node=path[1] if len(path) > 1 else None,
            failure_reason=f"Hit hop limit ({self.hop_cap})",
            hop_data=pd.DataFrame(hop_data_rows)
        )

    def _find_reachable_candidates(
        self,
        current: str,
        dst: str,
        curr_pos: np.ndarray,
        dst_pos: np.ndarray,
        pos_lookup: dict,
        metrics_lookup: dict
    ) -> List[dict]:
        """Find all reachable satellite candidates from current position."""
        candidates = []

        # Current to destination distance
        self_to_dst_km = self._distance(curr_pos, dst_pos)

        # Get current satellite metrics
        curr_metrics = metrics_lookup.get(current, {})

        for sat_id, pos_data in pos_lookup.items():
            # Skip current satellite and destination
            if sat_id == current or sat_id == dst:
                continue

            # Get candidate position
            cand_pos = np.array([pos_data['x'], pos_data['y'], pos_data['z']])

            # Check distance constraint
            src_to_cand_km = self._distance(curr_pos, cand_pos)
            if src_to_cand_km > COMM_RANGE_KM:
                continue

            # Check line-of-sight
            if not self._has_line_of_sight(curr_pos, cand_pos):
                continue

            # Calculate distances
            cand_to_dst_km = self._distance(cand_pos, dst_pos)

            # Get candidate metrics
            cand_metrics = metrics_lookup.get(sat_id, {})

            # Calculate network metrics
            delay_s = self._calculate_delay(
                src_to_cand_km,
                cand_metrics.get('cpu_load', 0.5),
                cand_metrics.get('compute_queue', 10.0)
            )
            snr_dB = self._calculate_snr(src_to_cand_km)

            # Add candidate
            candidates.append({
                'candidate': sat_id,
                'self_to_dst_km': self_to_dst_km,
                'cand_to_dst_km': cand_to_dst_km,
                'src_to_cand_km': src_to_cand_km,
                'delay_s': delay_s,
                'snr_dB': snr_dB,
                'time_to_next_down_s': np.random.uniform(50, 300),
                'self_cpu_load': curr_metrics.get('cpu_load', 0.5),
                'self_compute_queue': curr_metrics.get('compute_queue', 10.0),
                'self_service_rate': curr_metrics.get('service_rate', 0.7),
                'self_health_bad': curr_metrics.get('health_bad', 0),
                'cand_cpu_load': cand_metrics.get('cpu_load', 0.5),
                'cand_compute_queue': cand_metrics.get('compute_queue', 10.0),
                'cand_service_rate': cand_metrics.get('service_rate', 0.7),
                'cand_health_bad': cand_metrics.get('health_bad', 0)
            })

        return candidates

    @staticmethod
    def _distance(pos1: np.ndarray, pos2: np.ndarray) -> float:
        """Calculate Euclidean distance between two positions."""
        return np.linalg.norm(pos1 - pos2)

    @staticmethod
    def _has_line_of_sight(pos1: np.ndarray, pos2: np.ndarray) -> bool:
        """Check if two satellites have line-of-sight (simplified)."""
        # Check if line segment passes too close to Earth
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

        return closest_dist > EARTH_RADIUS_KM * 1.05

    @staticmethod
    def _calculate_delay(distance_km: float, cpu_load: float, compute_queue: float) -> float:
        """Calculate total delay including propagation, processing, and queuing."""
        SPEED_OF_LIGHT_KM_S = 299792.458

        # Propagation delay
        propagation = distance_km / SPEED_OF_LIGHT_KM_S

        # Processing delay (exponential with CPU load)
        processing = (0.1 * np.exp(4.0 * cpu_load)) / 1000.0

        # Queuing delay
        queuing = compute_queue * np.random.uniform(0.0005, 0.002)

        # Jitter
        jitter = np.random.uniform(-0.0001, 0.0001)

        return max(propagation + processing + queuing + jitter, propagation)

    @staticmethod
    def _calculate_snr(distance_km: float) -> float:
        """Calculate SNR based on distance (free-space path loss)."""
        base_snr = 75.0
        path_loss = 20.0 * np.log10(max(distance_km, 100.0))
        environmental_noise = np.random.normal(0, 3.0)
        fading = np.random.uniform(-2.0, 1.0)

        return np.clip(base_snr - path_loss + environmental_noise + fading, 8.0, 28.0)
