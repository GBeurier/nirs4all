"""Write the synthetic files of the guide: 30 specimens of 2 scans for training, and 3 specimens to predict."""

from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
BANDS = np.arange(1100, 1701, 20)


def band(center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((BANDS - center) / width) ** 2)


rng = np.random.default_rng(17)
protein = np.repeat(rng.uniform(8, 16, 33), 2)
water = np.repeat(rng.uniform(9, 14, 33), 2)
ash = np.repeat(rng.uniform(1, 2, 33), 2)
spectra = 0.03 * np.outer(protein, band(1500, 45)) + 0.05 * np.outer(water, band(1440, 60)) + 0.2 * band(1200, 50)
# Each scan has its own gain, offset and noise.
spectra = rng.uniform(0.8, 1.2, (66, 1)) * spectra + rng.uniform(-0.1, 0.1, (66, 1)) + rng.normal(0, 0.002, spectra.shape)
measured = protein + 2 * ash + np.repeat(rng.normal(0, 0.1, 33), 2)

names = [f"scan{i:02d}" for i in range(66)]
specimens = [f"seed{i // 2:02d}" for i in range(66)]
head = "sample_id,specimen," + ",".join(map(str, BANDS))
rows = [f"{names[i]},{specimens[i]}," + ",".join(f"{value:.5f}" for value in spectra[i]) for i in range(66)]
(HERE / "spectra.csv").write_text("\n".join([head + ",protein", *(f"{rows[i]},{measured[i]:.2f}" for i in range(60))]) + "\n")
(HERE / "new.csv").write_text("\n".join([head, *rows[60:]]) + "\n")
order = rng.permutation(60)  # the laboratory sends its table in another order
(HERE / "markers.csv").write_text("\n".join(["sample_id,ash,density", *(f"{names[i]},{ash[i]:.3f},{rng.normal(0.8, 0.02):.3f}" for i in order)]) + "\n")
