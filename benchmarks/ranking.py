"""Reproducible synthetic recommendation benchmark; no personal preferences."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np

from recommendation_engine import __version__, recommend
from recommendation_engine._common import write_json


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=positive, default=[600, 3000])
    parser.add_argument("--dimensions", type=positive, default=12)
    parser.add_argument("--top-k", type=positive, default=20)
    parser.add_argument("--repeats", type=positive, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {
        "benchmark_schema_version": "1.0.0",
        "package_version": __version__,
        "synthetic": True,
        "seed": 20261218,
        "dimensions": args.dimensions,
        "top_k": args.top_k,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.system(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "thread_limits": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
        },
        "measurement": "One warmup; sequential recommend calls including validation. "
        "Traced peak is a separate untimed call excluding input generation; it is not "
        "total process RSS or a concurrent-load benchmark.",
        "cases": [],
    }
    for size in args.sizes:
        rng = np.random.default_rng(report["seed"])
        profile = {
            "schema_version": "1.0.0",
            "space_id": f"synthetic:benchmark:{args.dimensions}:v1",
            "dimensions": args.dimensions,
            "positive_centroids": [
                {"values": rng.normal(size=args.dimensions).tolist(), "weight": weight}
                for weight in (0.65, 0.28, 0.07)
            ],
            "negative_centroids": [
                {"values": rng.normal(size=args.dimensions).tolist(), "weight": 1}
            ],
        }
        records = [
            {
                "schema_version": "1.0.0",
                "recording_id": f"synthetic:{i:09d}",
                "artists": [f"synthetic-artist:{i // 3}"],
                "recording_group_id": f"synthetic-group:{i // 2}",
                "available": True,
                "embedding": {
                    "space_id": profile["space_id"],
                    "dimensions": args.dimensions,
                    "values": rng.normal(size=args.dimensions).tolist(),
                },
            }
            for i in range(size)
        ]
        expected = recommend(profile, records, top_k=args.top_k)
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            result = recommend(profile, records, top_k=args.top_k)
            samples.append(time.perf_counter() - start)
            if result != expected:
                raise RuntimeError("Nondeterministic ranking result")
        tracemalloc.start()
        recommend(profile, records, top_k=args.top_k)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ids = [item["recording_id"] for item in expected["recommendations"]]
        report["cases"].append(
            {
                "candidates": size,
                "samples_seconds": samples,
                "median_seconds": statistics.median(samples),
                "sample_p95_seconds": float(np.quantile(samples, 0.95)),
                "ranking_traced_peak_bytes": peak,
                "result_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            }
        )
    write_json(report, args.output)


if __name__ == "__main__":
    main()
