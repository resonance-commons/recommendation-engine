"""Golden behavior captured from policy 0.2.0 before performance changes."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from recommendation_engine import recommend


def inputs(seed, dimensions=3):
    rng = random.Random(seed)
    profile = {
        "schema_version": "1.0.0",
        "space_id": "synthetic:compatibility:v1",
        "dimensions": dimensions,
        "as_of": "2026-12-18T00:00:00Z",
        "positive_centroids": [
            {"values": [1, 0, 0] + [0] * (dimensions - 3), "weight": 6},
            {"values": [0, 1, 0] + [0] * (dimensions - 3), "weight": 3},
            {"values": [-1, 0, 1] + [0] * (dimensions - 3), "weight": 1},
        ],
        "negative_centroids": [{"values": [0, 0, 1] + [0] * (dimensions - 3), "weight": 1}],
        "seed_recording_ids": ["synthetic:00"],
        "excluded_recording_ids": ["synthetic:10"],
        "seed_recording_group_ids": ["group:1"],
        "seen_recording_ids": [f"synthetic:{i:02d}" for i in range(0, 40, 3)],
    }
    records = []
    for i in range(40):
        values = [rng.randint(-3, 3) for _ in range(dimensions - 1)] + [1]
        if i % 4 == 0:
            values = [1, 1, 0] + [0] * (dimensions - 3)  # Exact ties and repeated vectors.
        records.append(
            {
                "schema_version": "1.0.0",
                "recording_id": f"synthetic:{i:02d}",
                "recording_group_id": f"group:{i // 2}",
                "artists": [f"Artist {i // 4}" if i % 2 else f" ARTIST  {i // 4} "],
                "available": None if i % 7 == 0 else i % 11 != 0,
                "embedding": {
                    "space_id": profile["space_id"],
                    "dimensions": dimensions,
                    "values": values,
                }
                if i % 13
                else None,
            }
        )
    rng.shuffle(records)
    return profile, records


CASES = json.loads((Path(__file__).parent / "fixtures" / "policy-0.2.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_ranking_retains_preoptimization_policy(case):
    profile, records = inputs(case["seed"], case.get("dimensions", 3))
    result = recommend(profile, records, **case["options"])
    expected = case["expected"]
    assert result["policy"] == expected["policy"]
    assert result["diagnostics"] == expected["diagnostics"]
    assert [item["recording_id"] for item in result["recommendations"]] == [
        item["recording_id"] for item in expected["recommendations"]
    ]
    selected_vectors = []

    def unit(values):
        array = np.asarray(values, dtype=np.float64)
        return array / np.linalg.norm(array)

    for rank, (actual, old) in enumerate(
        zip(result["recommendations"], expected["recommendations"], strict=True), 1
    ):
        assert actual["rank"] == rank
        assert actual["score"] == pytest.approx(old["score"], rel=1e-12, abs=1e-12)
        assert actual["recording"] == next(
            record for record in records if record["recording_id"] == actual["recording_id"]
        )
        # Independently verify explanations against the mathematical policy,
        # rather than storing hundreds of repeated reason objects in fixtures.
        values = unit(actual["recording"]["embedding"]["values"])
        center = old["centroid_index"]
        positive = np.clip(values @ unit(profile["positive_centroids"][center]["values"]), -1, 1)
        negative = max(
            [
                0,
                *(
                    np.clip(values @ unit(item["values"]), -1, 1)
                    for item in profile["negative_centroids"]
                ),
            ]
        )
        redundancy = max([0, *(np.clip(values @ previous, -1, 1) for previous in selected_vectors)])
        novelty = 0 if actual["recording_id"] in profile["seen_recording_ids"] else 0.05
        weight = case["options"]["relevance_weight"]
        reasons = actual["reasons"]
        assert [reason["code"] for reason in reasons] == [
            "positive_similarity",
            "negative_penalty",
            "novelty_bonus",
            "diversity_penalty",
        ]
        assert [reason["value"] for reason in reasons] == pytest.approx(
            [
                weight * positive,
                -weight * 0.5 * negative,
                weight * novelty,
                -(1 - weight) * redundancy,
            ],
            rel=1e-12,
            abs=1e-12,
        )
        assert reasons[0]["centroid_index"] == center
        assert reasons[0]["cosine_similarity"] == pytest.approx(positive, rel=1e-12, abs=1e-12)
        assert (
            reasons[0]["centroid_weight"] == expected["policy"]["positive_centroid_weights"][center]
        )
        assert sum(reason["value"] for reason in reasons) == pytest.approx(actual["score"])
        selected_vectors.append(values)
