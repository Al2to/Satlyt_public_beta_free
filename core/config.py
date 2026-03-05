"""
Configuration constants for satellite routing system.
"""
import os
from pathlib import Path

# Data paths
DEFAULT_DATA_PATH = Path(__file__).parent.parent / "artifacts" / "large_dataset.csv"
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"
CACHE_DIR = ARTIFACTS_DIR / "cache"
MODEL_PATH = ARTIFACTS_DIR / "model.pt"
GNN_MODEL_PATH = ARTIFACTS_DIR / "gnn_model.pt"
RL_AGENT_PATH = ARTIFACTS_DIR / "rl_agent.pt"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
PROFILE_PATH = ARTIFACTS_DIR / "profile.json"
TRAIN_REPORT_PATH = ARTIFACTS_DIR / "train_report.json"
EVAL_REPORT_PATH = ARTIFACTS_DIR / "eval_report.json"

# Dataset schema
REQUIRED_COLUMNS = [
    "episode", "tick_idx", "src", "dst", "candidate", "label",
    "self_to_dst_km", "cand_to_dst_km", "src_to_cand_km", "delay_s", "snr_dB", "time_to_next_down_s",
    "self_cpu_load", "self_compute_queue", "self_service_rate", "self_health_bad",
    "cand_cpu_load", "cand_compute_queue", "cand_service_rate", "cand_health_bad"
]

# Satellite IDs
SATELLITE_IDS = [f"sat-{i:02d}" for i in range(1, 6)]  # sat-01 to sat-05

# Feature engineering
NUMERIC_FEATURES = [
    "cand_to_dst_km", "delta_dst_km",
    "cand_cpu_load", "cand_compute_queue", "cand_service_rate", "cand_health_bad",
    "self_cpu_load", "self_compute_queue", "self_service_rate", "self_health_bad",
    "delay_s", "snr_dB", "time_to_next_down_s"
]

# Extended feature set (Phase 1 upgrades: derived + temporal + neighborhood)
NUMERIC_FEATURES_EXTENDED = NUMERIC_FEATURES + [
    # Advanced derived features
    "snr_weighted_dist", "resource_efficiency", "link_urgency", "hop_distance_ratio",
    # Temporal features (require multi-tick context)
    "dst_velocity", "cand_cpu_ema", "cand_queue_ema", "queue_accel",
    # Neighborhood features
    "nbr_avg_cpu", "nbr_avg_queue", "nbr_count", "cpu_vs_nbr", "queue_vs_nbr",
]

# Model hyperparameters
MLP_HIDDEN_DIMS = [64, 32, 16]
MLP_DROPOUT = 0.2
LEARNING_RATE = 0.001
BATCH_SIZE = 512
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 5

# Routing parameters
DEFAULT_HOP_CAP = 10
DEFAULT_ALPHA = 1.0  # distance weight (normalized)
DEFAULT_BETA = 1.5   # CPU load weight
DEFAULT_GAMMA = 1.0  # compute queue weight
DEFAULT_KAPPA = 4.0  # health penalty
DEFAULT_NONPROGRESS_PENALTY = 0.8

# Communication range (max distance for inter-satellite links)
COMM_RANGE_KM = 2500.0  # Maximum communication distance in km (increased from 750 for better connectivity)

# Line-of-sight enforcement
# All dataset links are validated for Earth occultation during generation
# Satellites cannot communicate through Earth - direct line-of-sight required

# Orbit visualization parameters (synthetic)
EARTH_RADIUS_KM = 6371.0
ORBIT_ALTITUDE_KM = 550.0  # LEO satellites
ORBIT_RADIUS_KM = EARTH_RADIUS_KM + ORBIT_ALTITUDE_KM

# Emulator integration (satellite_HIL)
EMULATOR_DIR = Path(
    os.getenv("SAT_HIL_EMULATOR_DIR", Path(__file__).parent.parent / "satellite_HIL" / "emulator")
)
DEFAULT_CEN_PORT = int(os.getenv("SAT_HIL_CEN_PORT", "8000"))
DEFAULT_CEN_BASE_URL = os.getenv("SAT_HIL_CEN_BASE_URL", f"http://127.0.0.1:{DEFAULT_CEN_PORT}")
DEFAULT_NODE_IDS = os.getenv("SAT_HIL_NODE_IDS", "sat-01,sat-02,sat-03,sat-04,sat-05").split(",")
DEFAULT_NODE_ROUTING_MODE = os.getenv("SAT_HIL_ROUTING_MODE", "heuristic")
DEFAULT_NODE_TRAFFIC_PROB = float(os.getenv("SAT_HIL_NODE_TRAFFIC_PROB", "0.35"))
EMULATOR_MODEL_PATH = os.getenv("SAT_HIL_MODEL_PATH", "model/model.pt")
EMULATOR_SCENARIO_PATH = os.getenv("SAT_HIL_DEFAULT_SCENARIO", "contacts_5sat_sameplane_1500km.json")
CEN_API_TIMEOUT_S = int(os.getenv("SAT_HIL_API_TIMEOUT_S", "5"))
