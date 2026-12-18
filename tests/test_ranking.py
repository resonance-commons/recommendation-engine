import json
import subprocess
import sys
from collections import Counter

import pytest

from recommendation_engine import recommend


def record(rid, values, *, artist=None, available=True, **extra):
    return {
        "schema_version": "1.0.0",
        "recording_id": rid,
        "artists": [artist or rid],
        "available": available,
        "embedding": {"space_id": "toy:1", "dimensions": 2, "values": values},
        **extra,
    }


def profile():
    return {
        "schema_version": "1.0.0",
        "space_id": "toy:1",
        "dimensions": 2,
        "positive_centroids": [{"values": [1, 0], "weight": 1}],
        "negative_centroids": [],
        "seed_recording_ids": ["seed"],
        "excluded_recording_ids": ["disliked"],
        "seen_recording_ids": [],
    }


def test_exclusions_availability_groups_and_explanation_arithmetic():
    candidates = [
        record("seed", [1, 0], recording_group_id="g1"),
        record("seed-reissue", [1, 0], recording_group_id="g1"),
        record("disliked", [1, 0]),
        record("offline", [1, 0], available=False),
        record("unknown", [1, 0], available=None),
        record("b", [0.9, 0.1]),
        record("a", [1, 0]),
    ]
    result = recommend(profile(), candidates, top_k=20)
    assert [r["recording_id"] for r in result["recommendations"]] == ["a", "b"]
    assert result["diagnostics"]["returned"] == 2
    for recommendation in result["recommendations"]:
        assert sum(reason["value"] for reason in recommendation["reasons"]) == pytest.approx(
            recommendation["score"]
        )


def test_artist_cap_does_not_relax_silently_and_ids_break_ties():
    candidates = [
        record("c", [1, 0], artist="Same"),
        record("b", [1, 0], artist="Same"),
        record("a", [1, 0], artist="Same"),
    ]
    result = recommend(profile(), candidates, top_k=3, max_per_artist=1)
    assert [r["recording_id"] for r in result["recommendations"]] == ["a"]


def test_negative_evidence_changes_order_and_diversity_changes_second_choice():
    candidates = [record("a", [1, 0]), record("b", [0.99, 0.1]), record("c", [0.3, 1])]
    diversified = recommend(profile(), candidates, top_k=2, relevance_weight=0.3)
    assert [r["recording_id"] for r in diversified["recommendations"]] == ["a", "c"]
    p = profile() | {
        "positive_centroids": [{"values": [1, 1], "weight": 1}],
        "negative_centroids": [{"values": [1, 0], "weight": 1}],
    }
    assert (
        recommend(p, [record("a", [1, 0]), record("b", [0, 1])], top_k=1)["recommendations"][0][
            "recording_id"
        ]
        == "b"
    )


def test_namespace_and_invalid_vectors_are_rejected_even_in_search_envelope():
    wrong = record("a", [1, 0])
    wrong["embedding"]["space_id"] = "other"
    with pytest.raises(ValueError, match="incompatible"):
        recommend(profile(), [wrong])
    with pytest.raises(ValueError, match="dimensions"):
        recommend(profile(), {"space_id": "toy:1", "dimensions": 3, "results": []})
    with pytest.raises(ValueError, match="zero"):
        recommend(profile(), [record("a", [0, 0])])
    with pytest.raises(ValueError, match="positive taste"):
        recommend(profile() | {"positive_centroids": []}, [record("a", [1, 0])])


def test_duplicate_ids_collapse_and_unknown_availability_requires_opt_in():
    a = record("a", [1, 0], available=None)
    assert recommend(profile(), [a, a.copy()])["recommendations"] == []
    assert (
        len(
            recommend(profile(), [a, a.copy()], include_unknown_availability=True)[
                "recommendations"
            ]
        )
        == 1
    )
    with pytest.raises(ValueError, match="Conflicting"):
        recommend(profile(), [a, a | {"artists": ["Other"]}])


def test_group_aliases_are_blocked_after_search_has_removed_seed_rows():
    p = profile() | {
        "seed_recording_group_ids": ["group:seed"],
        "excluded_recording_group_ids": ["group:disliked"],
    }
    candidates = [
        record("seed-reissue", [1, 0], recording_group_id="group:seed"),
        record("disliked-reissue", [1, 0], recording_group_id="group:disliked"),
        record("fresh", [0.9, 0.1], recording_group_id="group:fresh"),
    ]
    result = recommend(p, candidates)
    assert [r["recording_id"] for r in result["recommendations"]] == ["fresh"]
    assert result["diagnostics"]["excluded_or_seed"] == 2


def test_cli_search_results_envelope(tmp_path):
    p = tmp_path / "profile.json"
    p.write_text(json.dumps(profile()))
    candidates = tmp_path / "candidates.json"
    candidates.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "space_id": "toy:1",
                "dimensions": 2,
                "results": [
                    {"recording_id": "a", "similarity": 1, "recording": record("a", [1, 0])}
                ],
            }
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "recommendation_engine.cli",
            "recommend",
            "--profile",
            str(p),
            "--candidates",
            str(candidates),
            "--top-k",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["recommendations"][0]["recording_id"] == "a"


def test_recent_taste_outweighs_an_isolated_ten_year_old_like():
    p = profile() | {
        "positive_centroids": [
            {"values": [0, 1], "weight": 0.5 ** (3652 / 180)},
            {"values": [1, 0], "weight": 1},
        ]
    }
    candidates = [record("a-old", [0, 1]), record("z-recent", [1, 0])]
    result = recommend(p, candidates, top_k=1, relevance_weight=1)
    assert result["recommendations"][0]["recording_id"] == "z-recent"


def test_taste_shares_preserve_multiple_interests_and_are_scale_invariant():
    p = profile() | {
        "positive_centroids": [
            {"values": [1, 0], "weight": 0.8},
            {"values": [0, 1], "weight": 0.2},
        ]
    }
    candidates = [record(f"a-minority-{i:02d}", [0, 1]) for i in range(12)] + [
        record(f"z-majority-{i:02d}", [1, 0]) for i in range(12)
    ]
    result = recommend(p, candidates, top_k=10, relevance_weight=1)
    counts = Counter(item["reasons"][0]["centroid_index"] for item in result["recommendations"])
    assert counts == {0: 8, 1: 2}
    scaled = p | {
        "positive_centroids": [
            {"values": [1, 0], "weight": 80},
            {"values": [0, 1], "weight": 20},
        ]
    }
    other = recommend(scaled, candidates, top_k=10, relevance_weight=1)
    assert [r["recording_id"] for r in result["recommendations"]] == [
        r["recording_id"] for r in other["recommendations"]
    ]


def test_taste_allocation_keeps_availability_artist_and_group_constraints():
    p = profile() | {
        "positive_centroids": [
            {"values": [1, 0], "weight": 0.9},
            {"values": [0, 1], "weight": 0.1},
        ]
    }
    candidates = [record(f"dominant-{i}", [1, 0], artist="Same") for i in range(4)] + [
        record("minority-a", [0, 1], recording_group_id="alias"),
        record("minority-b", [0, 1], recording_group_id="alias"),
        record("minority-c", [0, 1]),
        record("unavailable", [1, 0], available=False),
    ]
    result = recommend(p, candidates, top_k=4, max_per_artist=1)
    ids = [item["recording_id"] for item in result["recommendations"]]
    assert ids[0] == "dominant-0"
    assert len(ids) == 3
    assert "unavailable" not in ids
    assert len(set(ids) & {"minority-a", "minority-b"}) == 1
