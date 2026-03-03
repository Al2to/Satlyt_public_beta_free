"""
Satellite Routing with Master-Node Selection - Streamlit App (Improved UX)

Run with:
    streamlit run app_improved.py
"""
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
import logging
import json
import math
from datetime import datetime

from core.config import (
    DEFAULT_DATA_PATH, CACHE_DIR, MODEL_PATH, SCALER_PATH, PROFILE_PATH, ARTIFACTS_DIR, EMULATOR_DIR,
    DEFAULT_HOP_CAP, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA, DEFAULT_KAPPA,
    DEFAULT_NONPROGRESS_PENALTY, DEFAULT_CEN_BASE_URL
)
from core.data_loader import (
    build_parquet_cache, load_partition, get_episodes, get_ticks, get_sats, load_raw_gz,
    sample_decision_groups
)
from core.profiling import profile_dataset, save_profile, load_profile
from core.baselines import BaselineSelector
from core.learned_ranker import LearnedRanker, save_train_report
from core.router import Router
from core.sim_router import SimulationRouter
from core.process_once_router import ProcessOnceRouter, ProcessingDelayModel, ProcessingDelayConfig, TimeSliceGraph
from core.learned_path_router import LearnedPathRouter
from core.route_sanity_checks import check_route as check_route_expanded, validate_and_report
from core.sanity_checks import check_route
from core.viz_orbits import create_orbit_visualization
from core.feature_engineering import add_derived_features
from core.mission_ui import render_mission_operations_tab
from satellite_HIL.emulator.services.scenario_generator import generate_oef
from satellite_HIL.emulator.data_generator.offline_generate_resource_routing import run_generator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ALGO_LABELS = {
    "comms_optimized": "Comms Optimized (min delay)",
    "cpu_optimized": "CPU Optimized (low load)",
    "learned_mlp": "Learned MLP (global path)"
}


def _safe_dataframe(df: pd.DataFrame, use_container_width: bool = True, height: int | None = None) -> None:
    """Render dataframes across Streamlit versions with graceful fallback."""
    kwargs = {"use_container_width": use_container_width}
    if height is not None:
        kwargs["height"] = height
    try:
        st.dataframe(df, hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(df, **kwargs)


def format_algorithm_label(name: str) -> str:
    return ALGO_LABELS.get(name, name)

# Page config
st.set_page_config(
    page_title="Satellite Routing System",
    page_icon="SAT",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("Satellite Routing with Master-Node Selection")
st.markdown(
    """
    <style>
    .css-1v0mbdj, .css-1nbs7pr, .stButton>button, .stDownloadButton>button {
        border-radius: 12px !important;
    }
    .tag-chip {
        display:inline-flex;
        align-items:center;
        padding:2px 10px;
        border-radius:12px;
        font-size:0.75rem;
        margin-right:6px;
    }
    .tag-chip.success {background:#1B4332;color:#D8F3DC;}
    .tag-chip.info {background:#1D3557;color:#A8DADC;}
    .metric-card {
        border-radius:12px;
        padding:12px 16px;
        background:rgba(255,255,255,0.05);
        border:1px solid rgba(255,255,255,0.08);
    }
    .panel-card {
        padding:20px;
        border-radius:16px;
        background:#111827;
        border:1px solid rgba(255,255,255,0.06);
    }
    .route-summary-table thead tr th {
        background:#0f172a !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)
st.markdown("---")


# Cached helpers
@st.cache_data
def load_cached_episodes():
    """Load list of available episodes."""
    return get_episodes(CACHE_DIR)


@st.cache_data
def load_cached_profile():
    """Load dataset profile if available."""
    if PROFILE_PATH.exists():
        return load_profile(PROFILE_PATH)
    return None


@st.cache_data
def load_episode_partition(episode: int):
    """Load a cached Parquet partition (with caching)."""
    return load_partition(episode, CACHE_DIR)


@st.cache_data
def compute_dataset_overview(episodes_tuple):
    """Aggregate dataset metrics directly from cached Parquet."""
    episodes = list(episodes_tuple)
    if not episodes:
        return None

    total_rows = 0
    total_groups = 0
    total_positive = 0
    tick_ids = set()
    satellites = set()

    for episode in episodes:
        df = load_episode_partition(episode)
        total_rows += len(df)
        total_positive += int((df['label'] == 1).sum())
        tick_ids.update(df['tick_idx'].unique().tolist())
        satellites.update(df['src'].unique().tolist())
        satellites.update(df['dst'].unique().tolist())
        satellites.update(df['candidate'].unique().tolist())
        total_groups += df.groupby(['episode', 'tick_idx', 'src', 'dst']).ngroups

    avg_candidates = (total_rows / total_groups) if total_groups else 0

    return {
        'total_rows': total_rows,
        'episodes': len(episodes),
        'ticks': len(tick_ids),
        'satellites': len(satellites),
        'decision_groups': total_groups,
        'avg_candidates': avg_candidates,
        'positive_rate': (total_positive / total_rows) if total_rows else 0,
        'positive_total': total_positive,
    }


def _cache_and_profile_dataset(data_path: Path, force: bool = False) -> None:
    build_parquet_cache(data_path, CACHE_DIR, force=force)
    sample_df = load_raw_gz(data_path, nrows=100000)
    profile = profile_dataset(sample_df)
    save_profile(profile)
    st.cache_data.clear()


@st.cache_data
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
        plane_idx = i % int(planes)
        raan = (2.0 * math.pi * plane_idx) / float(max(1, planes))
        base_phase = (2.0 * math.pi * i) / float(max(1, sat_count))
        theta = base_phase + 2.0 * math.pi * phase
        pos = _sat_pos_km(radius_km, theta, incl, raan)
        points.append(pos)
        ids.append(f"sat-{i+1:02d}")

    fig = go.Figure()

    # Draw a lightweight Earth sphere for context.
    u = np.linspace(0, 2 * np.pi, 28)
    v = np.linspace(0, np.pi, 16)
    xs = earth_r * np.outer(np.cos(u), np.sin(v))
    ys = earth_r * np.outer(np.sin(u), np.sin(v))
    zs = earth_r * np.outer(np.ones_like(u), np.cos(v))
    fig.add_trace(
        go.Surface(
            x=xs,
            y=ys,
            z=zs,
            opacity=0.18,
            showscale=False,
            colorscale=[[0, "#2D6CDF"], [1, "#6BA8FF"]],
            hoverinfo="skip",
            name="Earth",
        )
    )

    # Orbit guide rings per plane.
    ring_t = np.linspace(0, 2 * np.pi, 140)
    for p in range(int(max(1, planes))):
        raan = (2.0 * math.pi * p) / float(max(1, planes))
        ring = np.array([_sat_pos_km(radius_km, float(t), incl, raan) for t in ring_t])
        fig.add_trace(
            go.Scatter3d(
                x=ring[:, 0],
                y=ring[:, 1],
                z=ring[:, 2],
                mode="lines",
                line=dict(color="rgba(100,180,255,0.35)", width=2),
                hoverinfo="skip",
                name=f"Plane {p+1}",
                showlegend=False,
            )
        )

    pts = np.array(points)
    show_labels = len(ids) <= 120
    fig.add_trace(
        go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers+text" if show_labels else "markers",
            marker=dict(size=5, color="#F59E0B"),
            text=ids if show_labels else None,
            textposition="top center",
            name="Satellites",
            hovertemplate="%{text}<extra></extra>" if show_labels else "Satellite<extra></extra>",
        )
    )

    # Draw active links based on cutoff (high-level estimate).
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
                            x=[pa[0], pb[0]],
                            y=[pa[1], pb[1]],
                            z=[pa[2], pb[2]],
                            mode="lines",
                            line=dict(color="rgba(16,185,129,0.32)", width=2),
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )

    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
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
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers+text" if show_labels else "markers",
            marker=dict(size=5, color="#60A5FA"),
            text=ids if show_labels else None,
            textposition="top center",
            name="Satellites",
            hovertemplate="%{text}<extra></extra>" if show_labels else "Satellite<extra></extra>",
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
                x=[pa[0], pb[0]],
                y=[pa[1], pb[1]],
                z=[pa[2], pb[2]],
                mode="lines",
                line=dict(color="rgba(16,185,129,0.35)", width=2),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig, up_links_total, shown_links, snap["ticks"]


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _score_band(value: float, low: float, high: float) -> float:
    """Triangular score: 1 in [low, high], falls off linearly outside."""
    v = float(value)
    if low <= v <= high:
        return 1.0
    if v < low:
        return _clamp01(v / max(1e-6, low))
    # v > high
    return _clamp01(high / max(1e-6, v))


def _compute_graph_metrics_from_points(points: list[list[float]], cutoff_km: float):
    n = len(points)
    if n < 2:
        return {"avg_degree": 0.0, "density": 0.0, "largest_comp_ratio": 0.0, "edge_count": 0}

    nbrs = [[] for _ in range(n)]
    edge_count = 0
    cutoff = float(cutoff_km)
    for i in range(n):
        pi = np.array(points[i], dtype=float)
        for j in range(i + 1, n):
            pj = np.array(points[j], dtype=float)
            d = float(np.linalg.norm(pi - pj))
            if d <= cutoff:
                nbrs[i].append(j)
                nbrs[j].append(i)
                edge_count += 1

    degrees = [len(x) for x in nbrs]
    avg_degree = float(np.mean(degrees)) if degrees else 0.0
    density = (2.0 * edge_count) / float(n * (n - 1))

    # Largest connected component ratio
    seen = set()
    largest = 0
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        size = 0
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            size += 1
            for nxt in nbrs[cur]:
                if nxt not in seen:
                    stack.append(nxt)
        largest = max(largest, size)
    largest_ratio = largest / float(n)

    return {
        "avg_degree": avg_degree,
        "density": density,
        "largest_comp_ratio": largest_ratio,
        "edge_count": edge_count,
    }


def _compute_generated_points(
    sat_count: int,
    planes: int,
    altitude_km: float,
    inclination_deg: float,
    phase: float,
):
    earth_r = 6371.0
    radius_km = earth_r + float(altitude_km)
    incl = math.radians(float(inclination_deg))
    points = []
    for i in range(int(sat_count)):
        plane_idx = i % int(max(1, planes))
        raan = (2.0 * math.pi * plane_idx) / float(max(1, planes))
        base_phase = (2.0 * math.pi * i) / float(max(1, sat_count))
        theta = base_phase + 2.0 * math.pi * phase
        points.append(_sat_pos_km(radius_km, theta, incl, raan))
    return points


def _estimate_ml_readiness(
    sat_count: int,
    ticks: int,
    packets_per_tick: int,
    episodes: int,
    k_neg: int,
    avg_degree: float,
    largest_comp_ratio: float,
    density: float,
):
    reasons = []
    risks = []

    # Signal richness: enough alternatives per decision
    alt_score = _score_band(avg_degree, 2.0, 20.0)
    if avg_degree < 2.0:
        risks.append("Low neighbor count; many decisions may have no viable alternatives.")
    elif avg_degree > 30.0:
        risks.append("Very dense graph; decisions may be noisy and expensive to train.")
    else:
        reasons.append("Neighbor count supports multi-candidate decisions.")

    conn_score = _score_band(largest_comp_ratio, 0.85, 1.0)
    if largest_comp_ratio < 0.85:
        risks.append("Constellation is weakly connected; many source-destination pairs may be unreachable.")
    else:
        reasons.append("Connectivity is high enough for stable route supervision.")

    # Training volume (proxy)
    decision_volume = float(max(1, episodes) * max(1, ticks) * max(1, packets_per_tick))
    volume_score = _score_band(decision_volume, 50_000.0, 5_000_000.0)
    if decision_volume < 50_000:
        risks.append("Low decision volume; model may underfit.")
    else:
        reasons.append("Decision volume is sufficient for training.")

    # Class balance after negative sampling: target around 0.3-0.5 positives
    pos_rate = 1.0 / float(max(1, k_neg + 1))
    balance_score = _score_band(pos_rate, 0.25, 0.60)
    if pos_rate < 0.2:
        risks.append("High class imbalance from negative sampling; consider lower k-neg.")
    else:
        reasons.append("Positive/negative ratio is workable for the current learner.")

    sat_score = _score_band(float(sat_count), 20.0, 1500.0)
    if sat_count < 10:
        risks.append("Very small constellation limits topology diversity.")
    else:
        reasons.append("Constellation size offers useful topology variation.")

    # Penalize extreme density a bit (for cost/noise)
    density_penalty = 0.0
    if density > 0.35:
        density_penalty = min(0.25, (density - 0.35) * 0.8)
        risks.append("Link density is very high; runtime and label ambiguity may increase.")

    weighted = (
        0.28 * alt_score
        + 0.26 * conn_score
        + 0.22 * volume_score
        + 0.14 * balance_score
        + 0.10 * sat_score
    )
    weighted = max(0.0, weighted - density_penalty)
    score = int(round(100.0 * _clamp01(weighted)))

    if score >= 80:
        grade = "High"
        color = "success"
    elif score >= 60:
        grade = "Medium"
        color = "warning"
    else:
        grade = "Low"
        color = "error"

    return {
        "score": score,
        "grade": grade,
        "color": color,
        "reasons": reasons,
        "risks": risks,
        "decision_volume": int(decision_volume),
        "pos_rate": pos_rate,
    }


episodes = load_cached_episodes()
profile = load_cached_profile()
dataset_overview = compute_dataset_overview(tuple(episodes))

if 'data_path' not in st.session_state:
    st.session_state['data_path'] = str(DEFAULT_DATA_PATH)

control_col, main_col = st.columns([1.2, 2.8], gap="large")

with control_col:
    st.subheader("Data Path")
    data_path_str = st.text_input(
        "Dataset location",
        value=st.session_state['data_path'],
        label_visibility="collapsed"
    )
    if data_path_str != st.session_state['data_path']:
        st.session_state['data_path'] = data_path_str
    data_path = Path(st.session_state['data_path'])

    st.markdown("#### In-App Dataset Generation")
    st.caption("All generation controls are visible here and feed the live preview on the right.")

    constellation_mode = st.radio(
        "Constellation Source",
        options=["Use existing OEF JSON", "Generate new constellation"],
        key="gen_constellation_mode",
        horizontal=True,
    )

    json_candidates = sorted(
        [
            p for p in EMULATOR_DIR.glob("*.json")
            if p.name.startswith("contacts_") or p.name.startswith("generated_") or p.name.endswith("_scenario.json")
        ],
        key=lambda p: p.name,
    )

    selected_oef_path = None
    if constellation_mode == "Use existing OEF JSON":
        if not json_candidates:
            st.warning(f"No candidate OEF files found in `{EMULATOR_DIR}`.")
        else:
            default_idx = 0
            existing_default = "contacts_5sat_sameplane_1500km.json"
            names = [p.name for p in json_candidates]
            if existing_default in names:
                default_idx = names.index(existing_default)
            selected_oef_name = st.selectbox("OEF File", names, index=default_idx, key="gen_oef_select")
            selected_oef_path = EMULATOR_DIR / selected_oef_name
            sat_count = 0
            planes = 1
            altitude_km = 550.0
            inclination_deg = 53.0
            contact_cutoff_km = 1500.0
            step_s = 30
            duration_s = 1800
            scenario_name = "generated_ui_constellation.json"
    else:
        c1, c2, c3 = st.columns(3)
        sat_count = c1.number_input("Satellites", min_value=3, max_value=5000, value=8, step=1, key="gen_sat_count")
        planes = c2.number_input("Planes", min_value=1, max_value=256, value=2, step=1, key="gen_planes")
        altitude_km = c3.number_input("Altitude km", min_value=300.0, max_value=4000.0, value=550.0, step=10.0, key="gen_alt")

        c4, c5, c6 = st.columns(3)
        inclination_deg = c4.number_input("Inclination deg", min_value=0.0, max_value=98.0, value=53.0, step=1.0, key="gen_inc")
        contact_cutoff_km = c5.number_input("Cutoff km", min_value=200.0, max_value=15000.0, value=1500.0, step=100.0, key="gen_cutoff")
        step_s = c6.number_input("Tick step s", min_value=1, max_value=600, value=30, step=1, key="gen_step")

        c7, c8 = st.columns(2)
        duration_s = c7.number_input("Duration s", min_value=60, max_value=86400, value=1800, step=60, key="gen_duration")
        scenario_name = c8.text_input(
            "Scenario file",
            value="generated_ui_constellation.json",
            key="gen_scenario_name",
            help="Saved under artifacts/generated_scenarios/",
        ).strip()

    d1, d2, d3 = st.columns(3)
    episodes_to_generate = d1.number_input("Episodes", min_value=1, max_value=5000, value=20, step=1, key="gen_episodes")
    packets_per_tick = d2.number_input("Packets/tick", min_value=1, max_value=5000, value=40, step=1, key="gen_packets")
    max_hops = d3.number_input("Max hops", min_value=1, max_value=256, value=10, step=1, key="gen_max_hops")

    d4, d5 = st.columns(2)
    k_neg = d4.number_input("Negatives/decision", min_value=0, max_value=200, value=1, step=1, key="gen_k_neg")
    base_seed = d5.number_input("Seed", min_value=0, max_value=2_147_483_647, value=123, step=1, key="gen_seed")

    default_dataset_name = f"generated_resource_routing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv.gz"
    generated_dataset_name = st.text_input(
        "Dataset file",
        value=default_dataset_name,
        key="gen_dataset_name",
        help="Saved under artifacts/",
    ).strip()

    if constellation_mode == "Generate new constellation":
        tick_est = int(duration_s // max(1, step_s)) + 1
        pair_est = int(sat_count * (sat_count - 1) // 2)
        contact_edges_est = tick_est * pair_est
        decisions_est = int(episodes_to_generate) * tick_est * int(packets_per_tick)
        preview_points_for_readiness = _compute_generated_points(
            sat_count=int(sat_count),
            planes=int(planes),
            altitude_km=float(altitude_km),
            inclination_deg=float(inclination_deg),
            phase=float(st.session_state.get("constellation_preview_phase", 0.15)),
        )
        g_metrics = _compute_graph_metrics_from_points(
            preview_points_for_readiness,
            cutoff_km=float(contact_cutoff_km),
        )
        readiness = _estimate_ml_readiness(
            sat_count=int(sat_count),
            ticks=int(tick_est),
            packets_per_tick=int(packets_per_tick),
            episodes=int(episodes_to_generate),
            k_neg=int(k_neg),
            avg_degree=float(g_metrics["avg_degree"]),
            largest_comp_ratio=float(g_metrics["largest_comp_ratio"]),
            density=float(g_metrics["density"]),
        )
        if sat_count >= 500:
            st.warning(
                f"Large constellation: {sat_count} sats -> ~{pair_est:,} links/tick, "
                f"~{contact_edges_est:,} link rows total. This can be very heavy."
            )
        else:
            st.info(
                f"Estimate: ~{tick_est} ticks, ~{pair_est:,} links/tick, "
                f"~{contact_edges_est:,} link rows, ~{decisions_est:,} flow decisions."
            )
        msg = (
            f"ML readiness: **{readiness['score']}/100 ({readiness['grade']})**  "
            f"| avg degree {g_metrics['avg_degree']:.1f}  "
            f"| largest component {g_metrics['largest_comp_ratio']:.0%}  "
            f"| pos rate {readiness['pos_rate']:.0%}"
        )
        if readiness["color"] == "success":
            st.success(msg)
        elif readiness["color"] == "warning":
            st.warning(msg)
        else:
            st.error(msg)
        if readiness["risks"]:
            st.caption("Tune before generate: " + " | ".join(readiness["risks"][:3]))
    elif selected_oef_path is not None:
        snap = _load_oef_snapshot(str(selected_oef_path))
        if snap:
            points = [v.get("pos_km") for v in snap["vehicles"] if v.get("pos_km")]
            ids = {v.get("id") for v in snap["vehicles"] if v.get("id")}
            n_sats = len(ids)
            ticks = int(snap["ticks"])
            contacts = snap["contacts"]
            edge_count = len(contacts)
            avg_degree = (2.0 * edge_count / max(1, n_sats)) if n_sats > 0 else 0.0
            density = (
                (2.0 * edge_count) / float(max(1, n_sats * max(1, n_sats - 1)))
                if n_sats > 1 else 0.0
            )
            # Approximate connectivity from first tick via contact edges
            id_to_idx = {sid: i for i, sid in enumerate(sorted(ids))}
            nbrs = [[] for _ in range(n_sats)]
            for c in contacts:
                a = c.get("a")
                b = c.get("b")
                if a in id_to_idx and b in id_to_idx:
                    ia, ib = id_to_idx[a], id_to_idx[b]
                    nbrs[ia].append(ib)
                    nbrs[ib].append(ia)
            seen = set()
            largest = 0
            for i in range(n_sats):
                if i in seen:
                    continue
                stack = [i]
                size = 0
                while stack:
                    cur = stack.pop()
                    if cur in seen:
                        continue
                    seen.add(cur)
                    size += 1
                    for nxt in nbrs[cur]:
                        if nxt not in seen:
                            stack.append(nxt)
                largest = max(largest, size)
            largest_ratio = (largest / n_sats) if n_sats else 0.0

            readiness = _estimate_ml_readiness(
                sat_count=n_sats,
                ticks=ticks,
                packets_per_tick=int(packets_per_tick),
                episodes=int(episodes_to_generate),
                k_neg=int(k_neg),
                avg_degree=avg_degree,
                largest_comp_ratio=largest_ratio,
                density=density,
            )
            st.info(
                f"Selected OEF snapshot: {len(snap['vehicles'])} sats, "
                f"{len(snap['contacts'])} active links in first tick, {snap['ticks']} ticks."
            )
            msg = (
                f"ML readiness: **{readiness['score']}/100 ({readiness['grade']})**  "
                f"| avg degree {avg_degree:.1f}  "
                f"| largest component {largest_ratio:.0%}  "
                f"| pos rate {readiness['pos_rate']:.0%}"
            )
            if readiness["color"] == "success":
                st.success(msg)
            elif readiness["color"] == "warning":
                st.warning(msg)
            else:
                st.error(msg)
            if readiness["risks"]:
                st.caption("Tune before generate: " + " | ".join(readiness["risks"][:3]))

    if st.button("Generate + Cache Dataset", use_container_width=True, key="generate_dataset_btn", type="primary"):
        try:
            ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

            if not generated_dataset_name:
                raise ValueError("Dataset output name cannot be empty.")
            dataset_out_path = ARTIFACTS_DIR / generated_dataset_name

            if constellation_mode == "Generate new constellation":
                if not scenario_name:
                    raise ValueError("Scenario output name cannot be empty.")
                scenario_dir = ARTIFACTS_DIR / "generated_scenarios"
                scenario_dir.mkdir(parents=True, exist_ok=True)
                scenario_out_path = scenario_dir / scenario_name

                with st.spinner("Generating constellation scenario..."):
                    generate_oef(
                        out_path=str(scenario_out_path),
                        sat_count=int(sat_count),
                        duration_s=int(duration_s),
                        step_s=int(step_s),
                        altitude_km=float(altitude_km),
                        contact_cutoff_km=float(contact_cutoff_km),
                        planes=int(planes),
                        inclination_deg=float(inclination_deg),
                    )
                selected_oef_path = scenario_out_path

            if selected_oef_path is None:
                raise ValueError("No OEF source selected.")

            with st.spinner("Generating routing dataset..."):
                run_generator(
                    oef_path=str(selected_oef_path),
                    out_csv=str(dataset_out_path),
                    episodes=int(episodes_to_generate),
                    base_seed=int(base_seed),
                    packets_per_tick=int(packets_per_tick),
                    max_hops=int(max_hops),
                    k_neg=int(k_neg),
                )

            with st.spinner("Caching and profiling generated dataset..."):
                _cache_and_profile_dataset(dataset_out_path, force=True)

            st.session_state['data_path'] = str(dataset_out_path)
            st.success(f"Generated and cached dataset: {dataset_out_path}")
            st.rerun()
        except Exception as e:
            st.error(f"Generation failed: {e}")

    if st.button("Load / Cache Data", use_container_width=True, key="load_cache_btn"):
        with st.spinner("Building Parquet cache..."):
            try:
                _cache_and_profile_dataset(data_path, force=False)
                st.success("Data cached and profiled successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    status_html = ""
    if episodes:
        status_html += "<span class='tag-chip success'>cached</span>"
    else:
        status_html += "<span class='tag-chip info'>no cache</span>"
    if profile:
        status_html += "<span class='tag-chip success'>profiled</span>"
    else:
        status_html += "<span class='tag-chip info'>profiling needed</span>"
    st.markdown(status_html, unsafe_allow_html=True)

    if dataset_overview:
        st.markdown("#### Cache Snapshot")
        stat_cols = st.columns(2)
        stat_cols[0].metric("Rows Cached", f"{dataset_overview['total_rows']:,}")
        stat_cols[1].metric("Decision Groups", f"{dataset_overview['decision_groups']:,}")
        stat_cols = st.columns(2)
        stat_cols[0].metric("Positive Rate", f"{dataset_overview['positive_rate']:.1%}")
        stat_cols[1].metric("Satellites", dataset_overview['satellites'])
    else:
        st.info("Cache metrics will appear after data is loaded.")

    st.markdown("---")

    if not episodes:
        st.warning("No cached episodes detected yet. Load or cache data to continue.")
    else:
        def _default_episode():
            episode_candidates = list(episodes)
            if not episode_candidates:
                return 0
            return 0 if 0 in episode_candidates else episode_candidates[0]

        def _default_tick(ep: int) -> int:
            tick_values = get_ticks(ep, CACHE_DIR)
            if not tick_values:
                return 0
            return 0 if 0 in tick_values else tick_values[0]

        if 'selected_episode' not in st.session_state:
            st.session_state['selected_episode'] = _default_episode()
        if 'selected_tick' not in st.session_state:
            st.session_state['selected_tick'] = _default_tick(st.session_state['selected_episode'])

        st.subheader("Scenario Controls")
        st.caption("Optimized single-shell defaults to Episode 0 / Tick 0")
        active_episode = st.session_state['selected_episode']
        active_tick = st.session_state['selected_tick']
        st.markdown(f"**Active Scenario:** `ep_{active_episode:04d}`, tick `{active_tick}`")

        with st.expander("Override Scenario", expanded=False):
            manual_episode = st.selectbox(
                "Episode",
                options=episodes,
                index=list(episodes).index(active_episode) if active_episode in episodes else 0,
                key="episode_override_select"
            )
            tick_options = get_ticks(manual_episode, CACHE_DIR)
            if not tick_options:
                tick_options = [0]
            manual_tick = st.selectbox(
                "Tick Index",
                options=tick_options,
                index=tick_options.index(active_tick) if manual_episode == active_episode and active_tick in tick_options else 0,
                key="tick_override_select"
            )
            if st.button("Override Scenario", use_container_width=True, key="apply_override_btn"):
                st.session_state['selected_episode'] = manual_episode
                st.session_state['selected_tick'] = manual_tick
                active_episode = manual_episode
                active_tick = manual_tick
                st.success(f"Scenario pinned to Episode {manual_episode}, Tick {manual_tick}")

        st.subheader("Algorithm Selector")
        algo_options = ["comms_optimized", "cpu_optimized", "learned_mlp"]
        default_algo = st.session_state.get('selected_algorithm', "comms_optimized")
        algorithm = st.radio(
            "Routing Strategy",
            options=algo_options,
            index=algo_options.index(default_algo) if default_algo in algo_options else 0,
            format_func=format_algorithm_label,
            key="algo_radio"
        )
        st.session_state['selected_algorithm'] = algorithm

        if algorithm == "cpu_optimized":
            st.markdown("**CPU Optimization Weights**")
            alpha = st.slider("Alpha (Distance)", 0.0, 5.0, DEFAULT_ALPHA, 0.1)
            beta = st.slider("Beta (CPU Load)", 0.0, 5.0, DEFAULT_BETA, 0.1)
            gamma = st.slider("Gamma (Queue)", 0.0, 5.0, DEFAULT_GAMMA, 0.1)
            kappa = st.slider("Kappa (Health)", 0.0, 20.0, DEFAULT_KAPPA, 0.5)
            nonprogress_penalty = st.slider("Non-progress Penalty", 0.0, 200.0, DEFAULT_NONPROGRESS_PENALTY, 10.0)
        else:
            alpha = DEFAULT_ALPHA
            beta = DEFAULT_BETA
            gamma = DEFAULT_GAMMA
            kappa = DEFAULT_KAPPA
            nonprogress_penalty = DEFAULT_NONPROGRESS_PENALTY

        hop_cap = st.slider("Hop Limit", 1, 20, DEFAULT_HOP_CAP, help="Maximum hops allowed for all algorithms")

        if algorithm == "learned_mlp":
            st.subheader("Model Training")
            if st.button("Train Model", use_container_width=True, key="train_model_btn"):
                with st.spinner("Training model..."):
                    try:
                        def sample_episode(episode: int, frac: float) -> pd.DataFrame:
                            df_episode = load_partition(episode, CACHE_DIR)
                            return sample_decision_groups(df_episode, frac=frac, random_state=42)

                        train_parts = []
                        if len(episodes) > 0:
                            train_parts.append(sample_episode(episodes[0], 0.3))
                        if len(episodes) > 1:
                            train_parts.append(sample_episode(episodes[1], 0.3))

                        if not train_parts:
                            st.error("Need at least one episode to train.")
                            st.stop()

                        train_df = pd.concat(train_parts, ignore_index=True)
                        val_df = sample_episode(episodes[2], 0.2) if len(episodes) > 2 else None

                        ranker = LearnedRanker()
                        report = ranker.train(train_df, val_df)
                        ranker.save(MODEL_PATH)
                        save_train_report(report)
                        st.success(f"Model trained! ({report['epochs_trained']} epochs)")
                    except Exception as e:
                        st.error(f"Training error: {e}")

            if MODEL_PATH.exists():
                st.info(f"Model available at {MODEL_PATH}")
            else:
                st.warning("No trained model found. Train one above.")

selected_episode = st.session_state.get('selected_episode', 0)
selected_tick = st.session_state.get('selected_tick', 0)
algorithm = st.session_state.get('selected_algorithm', "comms_optimized")

with main_col:
    st.subheader("Constellation Preview")
    preview_phase = st.slider(
        "Preview Orbital Phase",
        min_value=0.0,
        max_value=1.0,
        value=0.15,
        step=0.01,
        help="High-level preview only. Used to rotate generated constellations.",
        key="constellation_preview_phase",
    )

    preview_mode = st.session_state.get("gen_constellation_mode", "Use existing OEF JSON")
    preview_fig = None
    preview_meta = ""

    if preview_mode == "Generate new constellation":
        sat_count = int(st.session_state.get("gen_sat_count", 8))
        planes = int(st.session_state.get("gen_planes", 2))
        altitude_km = float(st.session_state.get("gen_alt", 550.0))
        inclination_deg = float(st.session_state.get("gen_inc", 53.0))
        contact_cutoff_km = float(st.session_state.get("gen_cutoff", 1500.0))
        preview_fig, up_links, link_preview_limited = _build_generated_constellation_preview(
            sat_count=sat_count,
            planes=planes,
            altitude_km=altitude_km,
            inclination_deg=inclination_deg,
            contact_cutoff_km=contact_cutoff_km,
            phase=preview_phase,
        )
        if link_preview_limited:
            preview_meta = (
                f"Previewing generated constellation: {sat_count} sats, {planes} planes, "
                f"altitude {altitude_km:.0f} km. Link rendering is simplified for large constellations."
            )
        else:
            preview_meta = (
                f"Previewing generated constellation: {sat_count} sats, {planes} planes, "
                f"altitude {altitude_km:.0f} km, approx active links {up_links}."
            )
    else:
        oef_name = st.session_state.get("gen_oef_select", "contacts_5sat_sameplane_1500km.json")
        oef_path = EMULATOR_DIR / oef_name
        preview_fig, up_links_total, shown_links, tick_count = _build_existing_oef_preview(oef_path)
        if preview_fig is not None:
            preview_meta = (
                f"Previewing OEF `{oef_name}`: {tick_count} ticks, "
                f"{len(preview_fig.data[0].x)} satellites, active links in first tick {up_links_total} "
                f"(showing {shown_links})."
            )
        else:
            preview_meta = f"Unable to preview `{oef_name}`."

    if preview_fig is not None:
        st.plotly_chart(preview_fig, use_container_width=True)
    else:
        st.info("No preview available yet. Select or configure a constellation in the left panel.")
    st.caption(preview_meta)

if not episodes:
    with main_col:
        st.warning("Load the constellation dataset to unlock the Route Explorer.")
        st.stop()

with main_col:
    st.header("Route Explorer")

    controls_col1, controls_col2, controls_col3 = st.columns([3, 3, 1])
    with controls_col1:
        num_routes = st.number_input("Routes to find", min_value=5, max_value=100, value=20, step=5)
    with controls_col2:
        max_attempts = st.number_input("Max Attempts", min_value=100, max_value=5000, value=2000, step=100)
    with controls_col3:
        compute_btn = st.button("Generate Routes", use_container_width=True)

    hop_filter = st.multiselect(
        "Filter by Hop Count",
        options=list(range(2, hop_cap + 1)),
        default=[],
        help="Show only routes with specific hop counts (empty = show all)"
    )

    if compute_btn:
        with st.spinner("Loading episode data..."):
            episode_df = load_episode_partition(selected_episode)

        with st.spinner(f"Computing {num_routes} routes with {format_algorithm_label(algorithm)}..."):
            try:
                tick_df = episode_df[episode_df['tick_idx'] == selected_tick]
                unique_scenarios = tick_df[['src', 'dst']].drop_duplicates()

                if len(unique_scenarios) == 0:
                    st.error(f"No routing scenarios found for tick {selected_tick}")
                    st.stop()

                if algorithm in ['comms_optimized', 'cpu_optimized']:
                    selector = BaselineSelector(
                        'progress_greedy' if algorithm == 'comms_optimized' else 'progress_compute',
                        alpha=alpha,
                        beta=beta,
                        gamma=gamma,
                        kappa=kappa,
                        nonprogress_penalty=nonprogress_penalty
                    )
                    router = Router(selector, hop_cap=hop_cap)
                elif algorithm == 'learned_mlp':
                    if not MODEL_PATH.exists():
                        st.error("No trained model found. Please train a model first.")
                        st.stop()
                    selector = LearnedRanker()
                    selector.load(MODEL_PATH)
                    router = LearnedPathRouter(selector, hop_cap=hop_cap)
                else:
                    st.error(f"Unknown algorithm: {algorithm}")
                    st.stop()

                routes = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                attempts = 0
                scenario_pool = unique_scenarios.copy()

                while len(routes) < num_routes and attempts < max_attempts:
                    if len(scenario_pool) == 0:
                        scenario_pool = unique_scenarios.copy()

                    scenario = scenario_pool.sample(n=1, random_state=attempts).iloc[0]
                    scenario_pool = scenario_pool.drop(scenario.name)

                    src_sat = scenario['src']
                    dst_sat = scenario['dst']
                    attempts += 1

                    status_text.text(f"Searching... Found {len(routes)}/{num_routes} (attempt {attempts})")

                    route_result = router.route(
                        episode_df,
                        src=src_sat,
                        dst=dst_sat,
                        tick_idx=selected_tick,
                        episode=selected_episode
                    )

                    if route_result.success:
                        hops = len(route_result.path) - 1 if route_result.path else 0
                        proc_node = getattr(route_result, 'proc_node', getattr(route_result, 'master_node', 'N/A'))

                        if hasattr(route_result, 'get_aggregates'):
                            agg = route_result.get_aggregates()
                            total_time = agg.get('total_time', agg.get('total_delay_s', agg.get('total_edge_cost', 0.0)))
                            comm_delay = agg.get('total_comm_delay', agg.get('total_delay_s', 0.0))
                            proc_delay = agg.get('total_proc_delay', 0.0)
                            avg_cpu = agg.get('avg_cpu_load', 0.0)
                            avg_snr = agg.get('avg_snr_dB', 0.0)
                        else:
                            total_time = 0.0
                            comm_delay = 0.0
                            proc_delay = 0.0
                            avg_cpu = 0.0
                            avg_snr = 0.0

                        routes.append({
                            'id': len(routes),
                            'src': src_sat,
                            'dst': dst_sat,
                            'algorithm': format_algorithm_label(algorithm),
                            'algorithm_key': algorithm,
                            'master_node': getattr(route_result, 'master_node', 'N/A'),
                            'proc_node': proc_node,
                            'hops': hops,
                            'path': '  '.join(route_result.path),
                            'total_time': total_time,
                            'comm_delay': comm_delay,
                            'proc_delay': proc_delay,
                            'avg_cpu': avg_cpu,
                            'avg_snr': avg_snr,
                            'route_result': route_result
                        })

                    progress_bar.progress(min(attempts / max_attempts, len(routes) / num_routes))

                progress_bar.empty()
                status_text.empty()

                st.session_state['routes'] = routes
                st.session_state['episode_df'] = episode_df
                st.session_state['attempts'] = attempts

                if len(routes) == num_routes:
                    success_rate = 100 * len(routes) / attempts if attempts > 0 else 0
                    st.success(f"Found {len(routes)} successful routes (success {success_rate:.1f}%).")
                else:
                    st.warning(f"Found {len(routes)}/{num_routes} routes after {attempts} attempts.")

            except Exception as e:
                st.error(f"Error: {e}")
                import traceback
                st.code(traceback.format_exc())

    results_tab, analytics_inner_tab, orbit_inner_tab, mission_inner_tab = st.tabs(
        ["Results", "Analytics", "Orbit Viz", "Mission Operations"]
    )

    with results_tab:
        if 'routes' in st.session_state and len(st.session_state['routes']) > 0:
            routes = st.session_state['routes']

            if hop_filter:
                filtered_routes = [r for r in routes if r['hops'] in hop_filter]
            else:
                filtered_routes = routes

            st.markdown("### Available Routes")
            st.caption(f"Showing {len(filtered_routes)}/{len(routes)} routes")

            if len(filtered_routes) == 0:
                st.warning("No routes match the selected hop count filter.")
            else:
                summary_data = []
                for route in filtered_routes:
                    summary_data.append({
                        'ID': route['id'],
                        'Algorithm': route['algorithm'],
                        'Source': route['src'],
                        'Destination': route['dst'],
                        'Hops': route['hops'],
                        'Master Node': route['master_node'],
                        'Proc Node': route['proc_node'],
                        'Total Time (s)': f"{route['total_time']:.4f}",
                        'Comm (s)': f"{route['comm_delay']:.4f}",
                        'Proc (s)': f"{route['proc_delay']:.4f}",
                        'Avg SNR (dB)': f"{route['avg_snr']:.1f}"
                    })

                summary_df = pd.DataFrame(summary_data)
                _safe_dataframe(summary_df, use_container_width=True, height=400)

                st.markdown("### Route Details")
                route_map = {r['id']: r for r in filtered_routes}
                selected_route_id = st.selectbox(
                    "Select a route to view details:",
                    options=[r['id'] for r in filtered_routes],
                    format_func=lambda x: f"Route {x}: {route_map[x]['src']} -> {route_map[x]['dst']} ({route_map[x]['hops']} hops)"
                )

                if selected_route_id is not None:
                    route = route_map[selected_route_id]
                    route_result = route['route_result']

                    path_nodes = route_result.path
                    proc_node = route['proc_node']
                    highlighted_path = ' -> '.join([
                        f"**{node}** (PROC)" if node == proc_node else node
                        for node in path_nodes
                    ])

                    st.markdown(f"**Path:** {highlighted_path}")

                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("Algorithm", route['algorithm'])
                        st.metric("Master Node", route['master_node'])
                        st.metric("Processing Node", route['proc_node'])

                    with col2:
                        st.metric("Hops", route['hops'])
                        st.metric("Total Time", f"{route['total_time']:.4f} s")

                    with col3:
                        st.metric("Comm Delay", f"{route['comm_delay']:.4f} s")
                        st.metric("Proc Delay", f"{route['proc_delay']:.4f} s")

                    with col4:
                        st.metric("Avg CPU Load", f"{route['avg_cpu']:.1%}")
                        st.metric("Avg SNR", f"{route['avg_snr']:.1f} dB")

                    if len(route_result.hop_data) > 0:
                        st.markdown("#### Hop-by-Hop Details")
                        _safe_dataframe(route_result.hop_data, use_container_width=True)

                        csv = route_result.hop_data.to_csv(index=False)
                        st.download_button(
                            label="Download Hop Data CSV",
                            data=csv,
                            file_name=f"route_{route['id']}_{route['src']}_to_{route['dst']}.csv",
                            mime="text/csv"
                        )
                    else:
                        st.info("No hop data available for this route.")
        else:
            st.info("Click 'Generate Routes' to explore multiple routing scenarios")


# Analytics Tab (Hop analysis + algorithm comparison)
with analytics_inner_tab:
    hop_tab, compare_tab = st.tabs(
        ["Hop Analysis", "Algorithm Comparison"]
    )

    with hop_tab:
        st.subheader("Per-Hop Analysis")

        if 'routes' in st.session_state and len(st.session_state['routes']) > 0:
            routes = st.session_state['routes']
            route_map = {r['id']: r for r in routes}

            route_id = st.selectbox(
                "Select route for hop analysis:",
                options=[r['id'] for r in routes],
                format_func=lambda x: f"Route {x} - {route_map[x]['algorithm']}: {route_map[x]['src']} -> {route_map[x]['dst']} ({route_map[x]['hops']} hops)"
            )

            if route_id is not None:
                route = route_map[route_id]
                route_result = route['route_result']

                if route_result.success and len(route_result.hop_data) > 0:
                    st.dataframe(
                        route_result.hop_data,
                        use_container_width=True,
                        height=400
                    )

                    csv = route_result.hop_data.to_csv(index=False)
                    st.download_button(
                        label="Download Hop Data CSV",
                        data=csv,
                        file_name=f"route_{route['src']}_to_{route['dst']}_ep{selected_episode}_tick{selected_tick}.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No hop data available for this route.")
        else:
            st.info("No routes generated yet. Go to the Route Explorer tab and generate routes first.")


# Algorithm comparison tab content
    with compare_tab:
        st.subheader("Algorithm Comparison")
        st.markdown("Randomly sample a scenario and compare all routing strategies automatically.")

        shuffle_button = st.button("Shuffle Scenario & Compare", type="primary", key="compare_shuffle")
        compare_state = st.session_state.get('compare_results')

        if shuffle_button:
            episode_df = load_episode_partition(selected_episode)
            tick_df = episode_df[episode_df['tick_idx'] == selected_tick]
            unique_pairs = tick_df[['src', 'dst']].drop_duplicates()

            if len(unique_pairs) == 0:
                st.error(f"No scenarios available for Episode {selected_episode}, Tick {selected_tick}.")
            else:
                rand_state = int(np.random.randint(0, 1_000_000))
                scenario = unique_pairs.sample(n=1, random_state=rand_state).iloc[0]
                src_sat = scenario['src']
                dst_sat = scenario['dst']

                st.markdown("---")
                st.subheader(f"Comparing: {src_sat} -> {dst_sat} (Episode {selected_episode}, Tick {selected_tick})")

                algorithms = {}
                selector_greedy = BaselineSelector('progress_greedy')
                algorithms['Comms Optimized'] = Router(selector_greedy, hop_cap=hop_cap)

                selector_compute = BaselineSelector(
                    'progress_compute',
                    alpha=DEFAULT_ALPHA, beta=DEFAULT_BETA, gamma=DEFAULT_GAMMA,
                    kappa=DEFAULT_KAPPA, nonprogress_penalty=DEFAULT_NONPROGRESS_PENALTY
                )
                algorithms['CPU Optimized'] = Router(selector_compute, hop_cap=hop_cap)

                if MODEL_PATH.exists():
                    learned = LearnedRanker()
                    learned.load(MODEL_PATH)
                    algorithms['Learned MLP (Path)'] = LearnedPathRouter(learned, hop_cap=hop_cap)
                else:
                    st.warning("Learned MLP model not found. Only comparing baseline algorithms.")

                proc_delay_config = ProcessingDelayConfig(lambda_util=2.0, health_penalty=1000.0)
                proc_delay_model = ProcessingDelayModel(proc_delay_config)
                algorithms['ProcessOnce (Dijkstra)'] = ProcessOnceRouter(proc_delay_model=proc_delay_model, hop_cap=hop_cap)

                results = {}

                with st.spinner("Running comparison..."):
                    for algo_name, router in algorithms.items():
                        try:
                            route_result = router.route(
                                episode_df,
                                src=src_sat,
                                dst=dst_sat,
                                tick_idx=selected_tick,
                                episode=selected_episode
                            )
                            results[algo_name] = route_result
                        except Exception as e:
                            st.error(f"Error running {algo_name}: {e}")
                            results[algo_name] = None

                st.session_state['compare_results'] = {
                    'src': src_sat,
                    'dst': dst_sat,
                    'episode': selected_episode,
                    'tick': selected_tick,
                    'results': results
                }
                compare_state = st.session_state['compare_results']

        if compare_state:
            src_sat = compare_state['src']
            dst_sat = compare_state['dst']
            st.markdown("---")
            st.subheader(f"Latest Comparison: {src_sat} -> {dst_sat} (Episode {compare_state['episode']}, Tick {compare_state['tick']})")

            results = compare_state['results']

            st.markdown("### Results Comparison")
            comparison_data = []
            for algo_name, result in results.items():
                if result is None:
                    comparison_data.append({
                        'Algorithm': algo_name,
                        'Success': 'No',
                        'Hops': '-',
                        'Path Length': '-',
                        'Processing Node': '-',
                        'Timing': '-',
                        'Failure Reason': 'Error'
                    })
                elif result.success:
                    hops = len(result.path) - 1 if result.path else 0
                    proc_node = getattr(result, 'proc_node', getattr(result, 'master_node', 'N/A'))

                    if hasattr(result, 'get_aggregates'):
                        agg = result.get_aggregates()
                        if 'total_time' in agg:
                            timing = f"{agg['total_time']:.4f}s (comm: {agg.get('total_comm_delay', 0):.4f}s, proc: {agg.get('total_proc_delay', 0):.4f}s)"
                        elif 'total_delay_s' in agg:
                            timing = f"{agg['total_delay_s']:.4f}s"
                        else:
                            timing = 'N/A'
                    else:
                        timing = 'N/A (legacy router)'

                    comparison_data.append({
                        'Algorithm': algo_name,
                        'Success': 'Yes',
                        'Hops': hops,
                        'Path Length': len(result.path),
                        'Processing Node': proc_node,
                        'Timing': timing,
                        'Failure Reason': '-'
                    })
                else:
                    comparison_data.append({
                        'Algorithm': algo_name,
                        'Success': 'No',
                        'Hops': '-',
                        'Path Length': '-',
                        'Processing Node': '-',
                        'Timing': '-',
                        'Failure Reason': result.failure_reason
                    })

            comparison_df = pd.DataFrame(comparison_data)
            _safe_dataframe(comparison_df, use_container_width=True)

            st.markdown("### Path Details")
            for algo_name, result in results.items():
                if result and result.success:
                    with st.expander(f"{algo_name} - Path"):
                        proc_node = getattr(result, 'proc_node', None)
                        master_node = getattr(result, 'master_node', None)

                        if proc_node:
                            path_str = ' -> '.join([
                                f"**{node}** (PROC)" if node == proc_node else node
                                for node in result.path
                            ])
                        elif master_node:
                            path_str = ' -> '.join([
                                f"**{node}** (MASTER)" if node == master_node else node
                                for node in result.path
                            ])
                        else:
                            path_str = ' -> '.join(result.path)

                        st.markdown(f"**Path ({len(result.path)} nodes, {len(result.path)-1} hops):** {path_str}")

                        if len(result.hop_data) > 0:
                            _safe_dataframe(result.hop_data, use_container_width=True)
                        else:
                            st.info("No hop data available for this algorithm.")
        else:
            st.info("Click 'Shuffle Scenario & Compare' to run a randomized comparison.")


# Orbit Visualization Tab
with orbit_inner_tab:
    st.header("Satellite Constellation & Route")

    if 'routes' in st.session_state and len(st.session_state['routes']) > 0:
        routes = st.session_state['routes']
        route_map = {r['id']: r for r in routes}

        route_id = st.selectbox(
            "Select route to visualize:",
            options=[r['id'] for r in routes],
            format_func=lambda x: f"Route {x} - {route_map[x]['algorithm']}: {route_map[x]['src']} -> {route_map[x]['dst']} ({route_map[x]['hops']} hops)",
            key="viz_route_select"
        )

        if route_id is not None:
            route = route_map[route_id]
            route_result = route['route_result']

            @st.cache_data
            def load_sats_for_episode(episode):
                return get_sats(episode, CACHE_DIR)

            sats = load_sats_for_episode(selected_episode)

            time_phase = st.slider(
                "Orbital Phase",
                min_value=0.0,
                max_value=1.0,
                value=float(selected_tick % 100) / 100.0,
                step=0.01,
                help="Advances satellite positions along their orbits"
            )

            fig = create_orbit_visualization(
                satellites=route_result.path if route_result.success else sats,
                src=route['src'],
                dst=route['dst'],
                path=route_result.path if route_result.success else None,
                time_phase=time_phase,
                show_earth=True
            )

            st.plotly_chart(fig, use_container_width=True)

            st.caption("**Note:** Orbits are synthetic and deterministic based on satellite IDs. No STK integration.")
    else:
        st.info("Generate routes first in the Route Explorer tab to visualize them.")

with mission_inner_tab:
    st.subheader("Mission Operations")
    st.caption("Unified surface: stable embedded mission page by default.")
    mission_mode_labels = [
        "Integrated Controls (Lite, Recommended)",
        "Embedded (Stable)",
        "Integrated Controls (Experimental)",
    ]
    mission_mode_label = st.radio(
        "Mission UI Mode",
        options=mission_mode_labels,
        horizontal=True,
        key="mission_ui_mode",
    )
    mission_mode_map = {
        "Integrated Controls (Lite, Recommended)": "integrated_lite",
        "Embedded (Stable)": "embedded",
        "Integrated Controls (Experimental)": "integrated_experimental",
    }
    mission_mode = mission_mode_map.get(mission_mode_label, "integrated_lite")

    if mission_mode == "embedded":
        mission_base_url = st.text_input(
            "Mission UI Base URL",
            value=DEFAULT_CEN_BASE_URL,
            help="Use 127.0.0.1 for local control, or LAN IP when needed.",
            key="mission_base_url_embedded",
        )
        mission_url = f"{mission_base_url.rstrip('/')}/mission/ui"
        st.markdown(f"Embedded source: {mission_url}")
        st.code(
            "python satellite_HIL/emulator/cen_server.py --oef contacts_5sat_intermittent_1500km.json --host 0.0.0.0 --port 8000"
        )
        components.iframe(mission_url, height=980, scrolling=True)
    elif mission_mode == "integrated_lite":
        try:
            render_mission_operations_tab(show_snapshots=False)
        except Exception as exc:
            st.error(f"Mission Operations crashed: {exc}")
            import traceback
            st.code(traceback.format_exc())
    else:
        try:
            render_mission_operations_tab(show_snapshots=True)
        except Exception as exc:
            st.error(f"Mission Operations crashed: {exc}")
            import traceback
            st.code(traceback.format_exc())


# Footer
st.markdown("---")
st.caption(f"Built with Streamlit  Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
