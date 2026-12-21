"""Aggregate tighter rules over the original footprint cells. Supply the full GIS root."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd


def sensitivity(source, selected):
    rows = []
    with np.load(source) as layers, np.load(selected) as sites:
        for key, thresholds in [
            ("pop", (10, 20, 25)),
            ("prot_share", (0, 0.05, 0.10)),
            ("peat_share", (0, 0.25, 0.50)),
        ]:
            values = layers[key].ravel()[sites["cells"]]
            for ceiling in thresholds:
                lost = (values > ceiling).sum(axis=1)
                rows.append(
                    dict(
                        layer=key,
                        ceiling=ceiling,
                        cells_lost=lost.sum(),
                        sites_affected=(lost > 0).sum(),
                        max_site_loss=lost.max(),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    result = sensitivity(
        Path(sys.argv[1]) / "outputs/layers.npz", root / "outputs/recommended/final_cells.npz"
    )
    print(result.to_string(index=False))
    result.to_csv(root / "outputs/evidence/thresholds.csv", index=False)
