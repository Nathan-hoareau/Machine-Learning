"""Load the UCI Covertype dataset and build a fixed train / validation / test split.

Dataset: 581,012 samples (30 x 30 m cells of the Roosevelt National Forest, Colorado),
54 features, 7 classes (dominant tree species).

Features:
- 10 numeric: Elevation (m), Aspect (degrees azimuth), Slope (degrees),
  Horizontal/Vertical_Distance_To_Hydrology (m), Horizontal_Distance_To_Roadways (m),
  Hillshade_9am / Noon / 3pm (index 0-255), Horizontal_Distance_To_Fire_Points (m)
- 4 binary one-hot: Wilderness_Area_0..3
- 40 binary one-hot: Soil_Type_0..39

The split is stratified and seeded so that every script sees the same samples:
60 % train, 20 % validation (model selection), 20 % test (reported once).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
SEED = 0

CLASS_NAMES = [
    "Spruce/Fir",
    "Lodgepole Pine",
    "Ponderosa Pine",
    "Cottonwood/Willow",
    "Aspen",
    "Douglas-fir",
    "Krummholz",
]
NUMERIC_FEATURES = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]


def load_frame() -> tuple[pd.DataFrame, pd.Series]:
    """Return features as a DataFrame and labels as 0-based class indices (0..6)."""
    DATA_DIR.mkdir(exist_ok=True)
    bunch = fetch_covtype(data_home=DATA_DIR, as_frame=True)
    X = bunch.data
    y = (bunch.target - 1).rename("Cover_Type")
    return X, y


def load_splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {"train", "val", "test"} -> (X, y) as float32 / int64 arrays."""
    X, y = load_frame()
    X = X.to_numpy(dtype=np.float32)
    y = y.to_numpy(dtype=np.int64)
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED
    )
    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }
