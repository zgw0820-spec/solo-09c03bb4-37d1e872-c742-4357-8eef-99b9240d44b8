#!/usr/bin/env python3
"""Print a calibration/inference request body as JSON on stdout.

Usage: gen_batch.py ROWS MEAN_SHIFT SEED

Simulates the new camera: features are drawn from N(shift, 1) scaled by a
fixed per-channel factor, i.e. a distribution shift vs. version-1 stats
(mean 0, var 1). Uses only the standard library so the demo runs on a host
without NumPy installed.
"""

import json
import random
import sys

FEATURE_DIM = 8


def main() -> None:
    rows = int(sys.argv[1])
    shift = float(sys.argv[2])
    seed = int(sys.argv[3])
    rng = random.Random(seed)
    scale = [0.5 + 1.0 * i / (FEATURE_DIM - 1) for i in range(FEATURE_DIM)]
    features = [
        [rng.gauss(shift, 1.0) * scale[c] for c in range(FEATURE_DIM)]
        for _ in range(rows)
    ]
    json.dump({"features": features}, sys.stdout)


if __name__ == "__main__":
    main()
