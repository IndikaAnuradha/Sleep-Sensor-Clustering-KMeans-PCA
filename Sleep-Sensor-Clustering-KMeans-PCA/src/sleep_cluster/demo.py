"""Generate deliberately synthetic data for testing the software workflow."""

import numpy as np
import pandas as pd


def synthetic_dataset(n_per_group: int = 100, seed: int = 0) -> pd.DataFrame:
    """Illustrative artificial groups; NOT physiological observations or valid sleep stages."""
    if n_per_group < 2:
        raise ValueError("n_per_group must be at least 2.")
    rng = np.random.default_rng(seed)
    groups = []
    for respiration, movement, code in [(0, 2, 1), (3, 12, 2), (1, 30, 2), (15, 1, 4)]:
        groups.append(pd.DataFrame({
            "Respiration": np.maximum(0, rng.normal(respiration, .8, n_per_group)),
            "Movement": np.maximum(0, rng.normal(movement, 2, n_per_group)),
            "Sleepstage": np.clip(code + rng.integers(-1, 2, n_per_group), 1, 4),
        }))
    return pd.concat(groups, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
