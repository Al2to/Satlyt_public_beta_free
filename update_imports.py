import re

with open('app_improved.py', 'r') as f:
    text = f.read()

imports = """
from core.ui.data_utils import (
    load_cached_episodes, load_cached_profile, load_episode_partition,
    compute_dataset_overview, _cache_and_profile_dataset
)
from core.ui.math_utils import (
    _clamp01, _score_band, _compute_graph_metrics_from_points,
    _sat_pos_km, _compute_generated_points, _estimate_ml_readiness
)
from core.ui.constellation_generator import (
    _load_oef_snapshot, _build_generated_constellation_preview, _build_existing_oef_preview
)
from core.ui.route_explorer import render_algorithm_comparison, _safe_dataframe

"""

# Insert right after from satellite_HIL.emulator.data_generator.offline_generate_resource_routing import run_generator
text = re.sub(
    r'(from satellite_HIL\.emulator\.data_generator\.offline_generate_resource_routing import run_generator\n)',
    r'\1' + imports,
    text
)

with open('app_improved.py', 'w') as f:
    f.write(text)
