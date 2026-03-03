import json
import math
from pathlib import Path
import numpy as np
import plotly.graph_objects as go

def _load_oef_snapshot(oef_path: str):
    path = Path(oef_path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    ticks = payload if isinstance(payload, list) else [payload]
    if not ticks:
        return None
    tick0 = ticks[0]
    vehicles = tick0.get("vehicles", [])
    contacts = [c for c in tick0.get("contacts", []) if c.get("up", True)]
    return {"vehicles": vehicles, "contacts": contacts, "ticks": len(ticks)}

def _sat_pos_km(radius_km: float, theta: float, incl_rad: float, raan_rad: float):
    x1 = radius_km * math.cos(theta)
    y1 = radius_km * math.sin(theta) * math.cos(incl_rad)
    z1 = radius_km * math.sin(theta) * math.sin(incl_rad)
    cr = math.cos(raan_rad)
    sr = math.sin(raan_rad)
    x = x1 * cr - y1 * sr
    y = x1 * sr + y1 * cr
    z = z1
    return [x, y, z]

def _build_generated_constellation_preview(
    sat_count: int,
    planes: int,
    altitude_km: float,
    inclination_deg: float,
    contact_cutoff_km: float,
    phase: float,
):
    earth_r = 6371.0
    radius_km = earth_r + float(altitude_km)
    incl = math.radians(float(inclination_deg))
    points = []
    ids = []

    for i in range(int(sat_count)):
        plane_idx = i % int(max(1, planes))
        raan = (2.0 * math.pi * plane_idx) / float(max(1, planes))
        base_phase = (2.0 * math.pi * i) / float(max(1, sat_count))
        theta = base_phase + 2.0 * math.pi * phase
        pos = _sat_pos_km(radius_km, theta, incl, raan)
        points.append(pos)
        ids.append(f"sat-{i+1:02d}")

    fig = go.Figure()

    u = np.linspace(0, 2 * np.pi, 28)
    v = np.linspace(0, np.pi, 16)
    xs = earth_r * np.outer(np.cos(u), np.sin(v))
    ys = earth_r * np.outer(np.sin(u), np.sin(v))
    zs = earth_r * np.outer(np.ones_like(u), np.cos(v))
    fig.add_trace(
        go.Surface(
            x=xs, y=ys, z=zs, opacity=0.18, showscale=False,
            colorscale=[[0, "#2D6CDF"], [1, "#6BA8FF"]], hoverinfo="skip", name="Earth",
        )
    )

    ring_t = np.linspace(0, 2 * np.pi, 140)
    for p in range(int(max(1, planes))):
        raan = (2.0 * math.pi * p) / float(max(1, planes))
        ring = np.array([_sat_pos_km(radius_km, float(t), incl, raan) for t in ring_t])
        fig.add_trace(
            go.Scatter3d(
                x=ring[:, 0], y=ring[:, 1], z=ring[:, 2], mode="lines",
                line=dict(color="rgba(100,180,255,0.35)", width=2),
                hoverinfo="skip", name=f"Plane {p+1}", showlegend=False,
            )
        )

    pts = np.array(points)
    show_labels = len(ids) <= 120
    fig.add_trace(
        go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers+text" if show_labels else "markers",
            marker=dict(size=5, color="#F59E0B"),
            text=ids if show_labels else None, textposition="top center",
            name="Satellites", hovertemplate="%{text}<extra></extra>" if show_labels else "Satellite<extra></extra>",
        )
    )

    up_links = 0
    link_preview_limited = len(points) > 200
    if not link_preview_limited:
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                pa = np.array(points[i], dtype=float)
                pb = np.array(points[j], dtype=float)
                d = float(np.linalg.norm(pa - pb))
                if d <= float(contact_cutoff_km):
                    up_links += 1
                    fig.add_trace(
                        go.Scatter3d(
                            x=[pa[0], pb[0]], y=[pa[1], pb[1]], z=[pa[2], pb[2]],
                            mode="lines", line=dict(color="rgba(16,185,129,0.32)", width=2),
                            hoverinfo="skip", showlegend=False,
                        )
                    )

    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            aspectmode="data", bgcolor="rgba(0,0,0,0)",
        ), paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig, up_links, link_preview_limited

def _build_existing_oef_preview(oef_path: Path):
    snap = _load_oef_snapshot(str(oef_path))
    if not snap:
        return None, 0, 0, 0

    vehicles = snap["vehicles"]
    contacts = snap["contacts"]
    by_id = {v.get("id"): v.get("pos_km") for v in vehicles if v.get("id") and v.get("pos_km")}
    ids = list(by_id.keys())
    if not ids:
        return None, 0, 0, snap["ticks"]

    pts = np.array([by_id[sid] for sid in ids], dtype=float)
    fig = go.Figure()
    show_labels = len(ids) <= 120
    fig.add_trace(
        go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers+text" if show_labels else "markers",
            marker=dict(size=5, color="#60A5FA"),
            text=ids if show_labels else None, textposition="top center",
            name="Satellites", hovertemplate="%{text}<extra></extra>" if show_labels else "Satellite<extra></extra>",
        )
    )

    max_links_to_draw = 2500
    up_links_total = 0
    shown_links = 0
    link_step = max(1, len(contacts) // max_links_to_draw)
    for idx, c in enumerate(contacts):
        a = c.get("a")
        b = c.get("b")
        pa = by_id.get(a)
        pb = by_id.get(b)
        if not pa or not pb:
            continue
        up_links_total += 1
        if idx % link_step != 0:
            continue
        shown_links += 1
        fig.add_trace(
            go.Scatter3d(
                x=[pa[0], pb[0]], y=[pa[1], pb[1]], z=[pa[2], pb[2]],
                mode="lines", line=dict(color="rgba(16,185,129,0.35)", width=2),
                hoverinfo="skip", showlegend=False,
            )
        )

    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            aspectmode="data", bgcolor="rgba(0,0,0,0)",
        ), paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig, up_links_total, shown_links, snap["ticks"]
