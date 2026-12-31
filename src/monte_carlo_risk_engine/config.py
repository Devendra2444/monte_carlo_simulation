from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

@dataclass(frozen=True)
class SimulationConfig:
    ticker: str = "RELIANCE.NS"
    period: str = "2y"
    interval: str = "1d"
    auto_adjust: bool = True
    trading_days: int = 252
    num_simulations: int = 10000
    random_seed: int = 42
    confidence_level: float = 0.95

CONFIG = SimulationConfig()
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)