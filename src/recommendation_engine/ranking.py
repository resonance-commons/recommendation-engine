"""Transparent preference scoring followed by deterministic diversity reranking."""

import unicodedata
from collections import Counter

import numpy as np

from ._common import finite_number, identifier, recordings, schema_version, vector


def _centroids(profile, field):
    entries = profile.get(field, [])
    if not isinstance(entries, list):
        raise ValueError(f"{field} must be a list")
    result = []
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("Centroid must be an object")
        finite_number(item.get("weight"), "centroid weight", minimum=0)
        if item["weight"] == 0:
            raise ValueError("Centroid weight must be positive")
        _, _, values = vector(
            {
                "space_id": profile["space_id"],
                "dimensions": profile["dimensions"],
                "values": item.get("values"),
            }
        )
        result.append(values)
    return np.stack(result) if result else None


def _ids(profile, field):
    values = profile.get(field, [])
    if not isinstance(values, list):
        raise ValueError(f"{field} must be a list")
    return {identifier(value) for value in values}


def _artist(recording):
    names = recording.get("artists") or []
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError("artists must be a string list")
    if not names or not names[0].strip():
        return "unknown:" + recording["recording_id"]
    return " ".join(unicodedata.normalize("NFKC", names[0]).casefold().split())


def recommend(
    profile,
    candidates,
    *,
    top_k=20,
    relevance_weight=0.8,
    max_per_artist=2,
    include_unknown_availability=False,
):
    """Rank candidates with explicit score contributions, exclusions and diversity.

    No model is trained here. Positive affinity is the best compatible positive
    centroid; negatives subtract 0.5 times their nonnegative affinity. Unseen
    items receive a 0.05 novelty bonus before MMR weighting.
    """
    if not isinstance(profile, dict):
        raise ValueError("Taste profile must be an object")
    schema_version(profile.get("schema_version"), "taste profile schema_version")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(max_per_artist) is not int or max_per_artist < 1:
        raise ValueError("max_per_artist must be a positive integer")
    finite_number(relevance_weight, "relevance_weight", minimum=0)
    if relevance_weight > 1:
        raise ValueError("relevance_weight must not exceed one")
    if type(include_unknown_availability) is not bool:
        raise ValueError("include_unknown_availability must be boolean")
    space = identifier(profile.get("space_id"), "space_id")
    dimensions = profile.get("dimensions")
    positives = _centroids(profile, "positive_centroids")
    negatives = _centroids(profile, "negative_centroids")
    if positives is None:
        raise ValueError("No positive taste evidence; supply explicit seeds/likes first")
    excluded = _ids(profile, "excluded_recording_ids") | _ids(profile, "seed_recording_ids")
    seen = _ids(profile, "seen_recording_ids")
    if isinstance(candidates, dict) and candidates.get("space_id", space) != space:
        raise ValueError("Candidate envelope uses an incompatible embedding space")
    if isinstance(candidates, dict) and candidates.get("dimensions", dimensions) != dimensions:
        raise ValueError("Candidate envelope uses incompatible dimensions")
    documents = recordings(candidates)
    blocked_groups = {
        r.get("recording_group_id") or r["recording_id"]
        for r in documents
        if r["recording_id"] in excluded
    }
    blocked_groups.update(_ids(profile, "seed_recording_group_ids"))
    blocked_groups.update(_ids(profile, "excluded_recording_group_ids"))
    pool = []
    diagnostics = Counter()
    for recording in documents:
        rid = recording["recording_id"]
        embedding = recording.get("embedding")
        if embedding is None:
            diagnostics["missing_embedding"] += 1
            continue
        candidate_space, candidate_dimensions, values = vector(embedding)
        if (candidate_space, candidate_dimensions) != (space, dimensions):
            raise ValueError("Candidate and profile embeddings are incompatible")
        artist = _artist(recording)
        group = recording.get("recording_group_id") or rid
        identifier(group, "recording_group_id")
        if rid in excluded or group in blocked_groups:
            diagnostics["excluded_or_seed"] += 1
            continue
        if recording.get("available") is not True and not (
            include_unknown_availability and recording.get("available") is None
        ):
            diagnostics["not_confirmed_available"] += 1
            continue
        positive_scores = np.clip(positives @ values, -1, 1)
        centroid_index = int(np.argmax(positive_scores))
        positive = float(positive_scores[centroid_index])
        negative = (
            max(0.0, float(np.max(np.clip(negatives @ values, -1, 1))))
            if negatives is not None
            else 0.0
        )
        novelty = 0.05 if rid not in seen else 0.0
        pool.append(
            {
                "recording": recording,
                "values": values,
                "artist": artist,
                "group": group,
                "positive": positive,
                "negative": negative,
                "novelty": novelty,
                "centroid_index": centroid_index,
                "base": positive - 0.5 * negative + novelty,
            }
        )
    selected = []
    counts = Counter()
    groups = set()
    while pool and len(selected) < top_k:
        choices = []
        for item in pool:
            if counts[item["artist"]] >= max_per_artist or item["group"] in groups:
                continue
            redundancy = max(
                (
                    max(0.0, float(np.clip(item["values"] @ other["values"], -1, 1)))
                    for other in selected
                ),
                default=0.0,
            )
            score = relevance_weight * item["base"] - (1 - relevance_weight) * redundancy
            choices.append((score, item["recording"]["recording_id"], redundancy, item))
        if not choices:
            break
        score, _, redundancy, item = min(choices, key=lambda choice: (-choice[0], choice[1]))
        item["score"] = score
        item["redundancy"] = redundancy
        selected.append(item)
        counts[item["artist"]] += 1
        groups.add(item["group"])
        pool = [candidate for candidate in pool if candidate is not item]
    result = []
    for rank, item in enumerate(selected, 1):
        reasons = [
            {
                "code": "positive_similarity",
                "value": relevance_weight * item["positive"],
                "cosine_similarity": item["positive"],
                "centroid_index": item["centroid_index"],
            },
            {"code": "negative_penalty", "value": -relevance_weight * 0.5 * item["negative"]},
            {"code": "novelty_bonus", "value": relevance_weight * item["novelty"]},
            {"code": "diversity_penalty", "value": -(1 - relevance_weight) * item["redundancy"]},
        ]
        result.append(
            {
                "recording_id": item["recording"]["recording_id"],
                "rank": rank,
                "score": item["score"],
                "reasons": reasons,
                "recording": item["recording"],
            }
        )
    return {
        "schema_version": "1.0.0",
        "space_id": space,
        "dimensions": dimensions,
        "recommendations": result,
        "policy": {
            "relevance_weight": relevance_weight,
            "max_per_artist": max_per_artist,
            "availability": "include_unknown" if include_unknown_availability else "confirmed_only",
            "scores_are_probabilities": False,
        },
        "diagnostics": {**dict(diagnostics), "requested": top_k, "returned": len(result)},
    }
