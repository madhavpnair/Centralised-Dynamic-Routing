# Paths and configuration constants.
import json
from pathlib import Path

# Demo/  (this file is Demo/src/paths.py)
ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "model_config.json"
with open(CONFIG_PATH) as _f:
    _cfg = json.load(_f)

# Dataset
TIMESTAMPS = _cfg["TIMESTAMPS"]
MAX_NODES = _cfg["MAX_NODES"]
SEQ_LEN = _cfg["SEQ_LEN"]
TARGET_FEATURE = _cfg["TARGET_FEATURE"]

# Graph
TOP_K = _cfg["TOP_K"]
SIGMA_KM = _cfg["SIGMA_KM"]

# Training
BATCH_SIZE = _cfg["BATCH_SIZE"]
EPOCHS = _cfg["EPOCHS"]
LEARNING_RATE = _cfg["LEARNING_RATE"]
WEIGHT_DECAY = _cfg["WEIGHT_DECAY"]
DROPOUT = _cfg["DROPOUT"]

# Model
HORIZON_IDX = _cfg["HORIZON_IDX"]

# Region / matching / travel time
WINDOW_M = _cfg["WINDOW_M"]
BUFFER_M = _cfg["BUFFER_M"]
CRS = _cfg["CRS"]
MATCH_RADIUS = _cfg["MATCH_RADIUS"]
HEADING_THRESHOLD = _cfg["HEADING_THRESHOLD"]
BETA = _cfg["BETA"]
SAMPLE_IDX = _cfg["SAMPLE_IDX"]

# Folders
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
for _d in (OUTPUT_DIR, CHECKPOINT_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Raw / intermediate data files (data/raw)
RAW_PATH = DATA_DIR / "fixed_sensor_data.h5"
WEATHER_PATH = DATA_DIR / "fixed_sensor_weather.h5"
WEATHER_256_PATH = DATA_DIR / "fixed_sensor_weather_256.h5"
ROAD_PATH = DATA_DIR / "road_info.h5"
FINAL_PATH = DATA_DIR / "fixed_sensor_weather_road.h5"
SENSOR_PATH = DATA_DIR / "fixed_sensor_weather_road.h5"
DIST_PATH = DATA_DIR / "distance_matrix.h5"

# Model files (checkpoints)
CHECKPOINT_PATH = CHECKPOINT_DIR / "gwnet_mmtd_best_v4.pth"
SCALER_PATH = CHECKPOINT_DIR / "scaler_v3.npz"

# Processed files (data/processed)
GRAPH_PATH = OUTPUT_DIR / "demo_graph.graphml"
REGION_PATH = OUTPUT_DIR / "demo_region.npz"
MATCH_PATH = OUTPUT_DIR / "sensor_osm_matches.csv"
MAPPING_PATH = OUTPUT_DIR / "sensor_gwn_osm_mapping.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "gwn_osm_predictions.csv"
DYNAMIC_WEIGHTS_PATH = OUTPUT_DIR / "gwn_osm_dynamic_weights.csv"
