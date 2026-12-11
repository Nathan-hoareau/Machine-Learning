"""Feature engineering for Covertype: new columns built from the 10 numeric features.

Each new feature encodes a piece of domain knowledge that a model would otherwise have to
reconstruct from several raw columns:
- Euclidean distance to water: the dataset gives the horizontal and vertical distances
  separately (m).
- Elevation of the nearest water (Elevation - Vertical_Distance_To_Hydrology, m): species
  depend on the altitude of the valley, not only of the cell.
- Sums and differences of the horizontal distances to water, roads and fire points (m):
  they approximate the relative position of the cell between these landmarks.
- Mean hill shade (index 0-255): overall amount of sun.
- Aspect as sine / cosine: aspect is an angle, so 0 deg and 360 deg are the same direction,
  which a raw number cannot express.
- Soil type and wilderness area as a single integer index: a tree can then split on the
  soil with one threshold instead of 40 binary columns.
"""

import numpy as np

from src.data import NUMERIC_FEATURES

col = {name: i for i, name in enumerate(NUMERIC_FEATURES)}


def engineer(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Return the 13 new features (n_samples, 13) and their names. X holds the 54 raw columns."""
    elev = X[:, col["Elevation"]]
    hdh = X[:, col["Horizontal_Distance_To_Hydrology"]]
    vdh = X[:, col["Vertical_Distance_To_Hydrology"]]
    road = X[:, col["Horizontal_Distance_To_Roadways"]]
    fire = X[:, col["Horizontal_Distance_To_Fire_Points"]]
    aspect = np.deg2rad(X[:, col["Aspect"]])
    shade = X[:, [col["Hillshade_9am"], col["Hillshade_Noon"], col["Hillshade_3pm"]]]
    new = {
        "Euclidean_Distance_To_Hydrology": np.hypot(hdh, vdh),
        "Elevation_Of_Hydrology": elev - vdh,
        "Hydrology_plus_Fire": hdh + fire,
        "Hydrology_minus_Fire": np.abs(hdh - fire),
        "Hydrology_plus_Road": hdh + road,
        "Hydrology_minus_Road": np.abs(hdh - road),
        "Fire_plus_Road": fire + road,
        "Fire_minus_Road": np.abs(fire - road),
        "Hillshade_mean": shade.mean(axis=1),
        "Aspect_sin": np.sin(aspect),
        "Aspect_cos": np.cos(aspect),
        "Wilderness_index": X[:, 10:14].argmax(axis=1),
        "Soil_index": X[:, 14:54].argmax(axis=1),
    }
    return np.column_stack(list(new.values())).astype(np.float32), list(new)


def with_engineered(X: np.ndarray) -> np.ndarray:
    """The 54 raw columns followed by the 13 engineered ones (67 columns)."""
    return np.hstack([X, engineer(X)[0]])
