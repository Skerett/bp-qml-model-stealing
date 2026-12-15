from enum import Enum
from pathlib import Path

# Shared project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
VICTIMS_DIR = ARTIFACTS_DIR / "victims"
STOLEN_DATASETS_DIR = ARTIFACTS_DIR / "stolen_datasets"
RESULTS_DIR = ARTIFACTS_DIR / "results"

class AnsatzType(str, Enum):
    REAL_AMPLITUDES = "real_amplitudes"
    EFFICIENT_SU2 = "efficient_su2"

class ApiMode(str, Enum):
    CONFIDENCE_SCORE = "confidence_score"
    HARD_LABEL = "hard_label"
    ROUNDED = "rounded"
    NOISY = "noisy"
