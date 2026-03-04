"""
Synthetic 3D orbit visualization using Plotly.
"""
import numpy as np
import plotly.graph_objects as go
from typing import List, Optional
import hashlib

from .config import EARTH_RADIUS_KM, ORBIT_RADIUS_KM

# Color scheme
COLOR_EARTH = '#1f77b4'
COLOR_SRC = '#2ca02c'
COLOR_DST = '#d62728'
COLOR_PATH = '#ff7f0e'
COLOR_OTHER = '#7f7f7f'
COLOR_LINK = '#1f77b4'


def sat_id_to_hash(sat_id: str) -> int:
    """
    Convert satellite ID to deterministic hash for orbit parameters.
    """
    return int(hashlib.md5(sat_id.encode()).hexdigest()[:8], 16)


def generate_synthetic_orbit(sat_id: str, time_phase: float = 0.0) -> tuple:
    """
    Generate synthetic orbital position for a satellite.

    Uses deterministic hashing to assign each satellite:
    - A fixed orbital plane (inclination and RAAN)
    - A time-varying position along that orbit

    Args:
        sat_id: Satellite identifier
        time_phase: Time parameter (0-1) for position along orbit

    Returns:
        (x, y, z) position in km
    """
    hash_val = sat_id_to_hash(sat_id)

    # Derive orbital parameters from hash
    # Inclination: 50-60 degrees (typical LEO)
    inclination = 50 + (hash_val % 100) / 10.0  # 50-60 degrees

    # RAAN (Right Ascension of Ascending Node): 0-360 degrees
    raan = (hash_val % 360)

    # Argument of periapsis: distribute evenly
    arg_periapsis = ((hash_val // 360) % 360)

    # True anomaly: varies with time
    true_anomaly = (arg_periapsis + time_phase * 360) % 360

    # Convert to radians
    inc_rad = np.radians(inclination)
    raan_rad = np.radians(raan)
    aop_rad = np.radians(arg_periapsis)
    ta_rad = np.radians(true_anomaly)

    # Position in orbital plane
    r = ORBIT_RADIUS_KM
    x_orb = r * np.cos(ta_rad)
    y_orb = r * np.sin(ta_rad)
    z_orb = 0

    # Rotation matrices to transform to Earth-centered inertial frame
    # Rotate by argument of periapsis
    cos_aop, sin_aop = np.cos(aop_rad), np.sin(aop_rad)
    x1 = cos_aop * x_orb - sin_aop * y_orb
    y1 = sin_aop * x_orb + cos_aop * y_orb
    z1 = z_orb

    # Rotate by inclination
    cos_inc, sin_inc = np.cos(inc_rad), np.sin(inc_rad)
    x2 = x1
    y2 = cos_inc * y1 - sin_inc * z1
    z2 = sin_inc * y1 + cos_inc * z1

    # Rotate by RAAN
    cos_raan, sin_raan = np.cos(raan_rad), np.sin(raan_rad)
    x = cos_raan * x2 - sin_raan * y2
    y = sin_raan * x2 + cos_raan * y2
    z = z2

    return x, y, z


def create_earth_sphere(resolution: int = 30) -> go.Surface:
    """
    Create 3D sphere representing Earth.

    Args:
        resolution: Number of points in each dimension

    Returns:
        Plotly Surface trace
    """
    theta = np.linspace(0, 2 * np.pi, resolution)
    phi = np.linspace(0, np.pi, resolution)
    theta_grid, phi_grid = np.meshgrid(theta, phi)

    x = EARTH_RADIUS_KM * np.sin(phi_grid) * np.cos(theta_grid)
    y = EARTH_RADIUS_KM * np.sin(phi_grid) * np.sin(theta_grid)
    z = EARTH_RADIUS_KM * np.cos(phi_grid)

    earth = go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0, COLOR_EARTH], [1, COLOR_EARTH]],
        showscale=False,
        opacity=0.7,
        name='Earth',
        hoverinfo='skip'
    )

    return earth


def create_orbit_visualization(
    satellites: List[str],
    src: Optional[str] = None,
    dst: Optional[str] = None,
    path: Optional[List[str]] = None,
    time_phase: float = 0.0,
    show_earth: bool = True
) -> go.Figure:
    """
    Create 3D orbit visualization with satellites and route.

    Args:
        satellites: List of all satellite IDs to show
        src: Source satellite (highlighted green)
        dst: Destination satellite (highlighted red)
        path: Route path (highlighted orange, with links)
        time_phase: Time parameter for orbit positions (0-1)
        show_earth: Whether to show Earth sphere

    Returns:
        Plotly Figure
    """
    fig = go.Figure()

    # Add Earth if requested
    if show_earth:
        earth = create_earth_sphere()
        fig.add_trace(earth)

    # Compute satellite positions
    sat_positions = {}
    for sat_id in satellites:
        x, y, z = generate_synthetic_orbit(sat_id, time_phase)
        sat_positions[sat_id] = (x, y, z)

    # Determine satellite colors and sizes
    path_set = set(path) if path else set()

    for sat_id in satellites:
        x, y, z = sat_positions[sat_id]

        # Determine color and size
        if sat_id == src:
            color = COLOR_SRC
            size = 12
            name = f'{sat_id} (SRC)'
        elif sat_id == dst:
            color = COLOR_DST
            size = 12
            name = f'{sat_id} (DST)'
        elif sat_id in path_set:
            color = COLOR_PATH
            size = 10
            name = f'{sat_id} (PATH)'
        else:
            color = COLOR_OTHER
            size = 6
            name = sat_id

        # Add satellite marker
        fig.add_trace(go.Scatter3d(
            x=[x], y=[y], z=[z],
            mode='markers+text',
            marker=dict(size=size, color=color),
            text=sat_id,
            textposition='top center',
            name=name,
            hovertemplate=f'<b>{sat_id}</b><br>x: {x:.0f} km<br>y: {y:.0f} km<br>z: {z:.0f} km<extra></extra>'
        ))

    # Add path links
    if path and len(path) > 1:
        for i in range(len(path) - 1):
            sat_from = path[i]
            sat_to = path[i + 1]

            if sat_from in sat_positions and sat_to in sat_positions:
                x_from, y_from, z_from = sat_positions[sat_from]
                x_to, y_to, z_to = sat_positions[sat_to]

                fig.add_trace(go.Scatter3d(
                    x=[x_from, x_to],
                    y=[y_from, y_to],
                    z=[z_from, z_to],
                    mode='lines',
                    line=dict(color=COLOR_LINK, width=4),
                    name=f'{sat_from} → {sat_to}',
                    hoverinfo='name',
                    showlegend=False
                ))

    # Set layout
    max_range = ORBIT_RADIUS_KM * 1.2

    fig.update_layout(
        scene=dict(
            xaxis=dict(range=[-max_range, max_range], showgrid=True, title='X (km)'),
            yaxis=dict(range=[-max_range, max_range], showgrid=True, title='Y (km)'),
            zaxis=dict(range=[-max_range, max_range], showgrid=True, title='Z (km)'),
            aspectmode='cube',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2)
            )
        ),
        title='Satellite Constellation and Route',
        showlegend=True,
        height=700,
        margin=dict(l=0, r=0, t=40, b=0)
    )

    return fig


def create_orbit_visualization_from_df(
    df: 'pd.DataFrame',
    highlight_src: Optional[str] = None,
    highlight_dst: Optional[str] = None,
    path: Optional[List[str]] = None,
    time_phase: float = 0.0
) -> go.Figure:
    """
    Convenience wrapper to create visualization from a dataframe.

    Args:
        df: DataFrame containing satellite data
        highlight_src: Source satellite to highlight
        highlight_dst: Destination satellite to highlight
        path: Route path to show (when provided, only these satellites are shown)
        time_phase: Time parameter for orbit positions

    Returns:
        Plotly Figure
    """
    # If path is provided, only show satellites in the path
    if path and len(path) > 0:
        satellites = path
    else:
        # Otherwise, extract unique satellites from dataframe
        satellites = list(set(df['src'].unique()) |
                         set(df['dst'].unique()) |
                         set(df['candidate'].unique()))

    return create_orbit_visualization(
        satellites=satellites,
        src=highlight_src,
        dst=highlight_dst,
        path=path,
        time_phase=time_phase,
        show_earth=True
    )


def create_animated_orbit_visualization(
    satellites: List[str],
    src: Optional[str] = None,
    dst: Optional[str] = None,
    path: Optional[List[str]] = None,
    num_frames: int = 60
) -> go.Figure:
    """
    Create animated 3D orbit visualization.

    Args:
        satellites: List of satellite IDs
        src: Source satellite
        dst: Destination satellite
        path: Route path
        num_frames: Number of animation frames

    Returns:
        Plotly Figure with animation
    """
    # Create base figure
    fig = create_orbit_visualization(
        satellites, src, dst, path, time_phase=0.0, show_earth=True
    )

    # Create animation frames
    frames = []
    for frame_idx in range(num_frames):
        time_phase = frame_idx / num_frames

        frame_fig = create_orbit_visualization(
            satellites, src, dst, path, time_phase=time_phase, show_earth=True
        )

        frames.append(go.Frame(
            data=frame_fig.data,
            name=str(frame_idx)
        ))

    fig.frames = frames

    # Add play/pause buttons
    fig.update_layout(
        updatemenus=[{
            'type': 'buttons',
            'showactive': False,
            'buttons': [
                {
                    'label': 'Play',
                    'method': 'animate',
                    'args': [None, {
                        'frame': {'duration': 50, 'redraw': True},
                        'fromcurrent': True,
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }]
                },
                {
                    'label': 'Pause',
                    'method': 'animate',
                    'args': [[None], {
                        'frame': {'duration': 0, 'redraw': False},
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }]
                }
            ],
            'x': 0.1,
            'y': 1.15
        }],
        sliders=[{
            'active': 0,
            'steps': [
                {
                    'label': str(i),
                    'method': 'animate',
                    'args': [[str(i)], {
                        'frame': {'duration': 0, 'redraw': True},
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }]
                }
                for i in range(num_frames)
            ],
            'x': 0.1,
            'y': 0,
            'len': 0.9
        }]
    )

    return fig
