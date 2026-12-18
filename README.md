# Recommendation Engine

Deterministic, explainable local ranking for [Resonance Commons](https://github.com/resonance-commons). Version 0.1.0 consumes a compatible taste profile and candidate recordings, applies explicit exclusions and availability, then diversifies the resulting list. It performs no network calls, account access or model training.

```sh
uv sync --locked --dev
uv run --locked recommendation-engine recommend --profile examples/profile.json \
  --candidates examples/recordings.json --top-k 2 --output /tmp/recommendations.json
```

```python
from recommendation_engine import recommend

result = recommend(profile, candidates, top_k=20, relevance_weight=0.8, max_per_artist=2)
```

Python 3.12+ and NumPy are required. Every component builds and tests independently; it consumes JSON rather than importing sibling internals. The examples are synthetic vectors, not measured audio or real preferences.

The [contract](docs/contracts.md) is version 1.0.0. Candidates accept an array, a recordings envelope or the `music-search` results envelope. Profile/candidate namespaces and dimensions must agree. Zero, nonnumeric, nonfinite and incompatible vectors fail; absent embeddings are counted and skipped. Identical duplicate recording IDs collapse, conflicting duplicates fail. Positive evidence is required; an empty profile fails with an actionable cold-start message.

The default policy is transparent:

1. Exclude explicit dislikes and positive seeds. Known duplicate groups in the profile’s optional `seed_recording_group_ids` and `excluded_recording_group_ids` are excluded even when retrieval has already removed the seed rows. Legacy profiles without those fields retain candidate-based group detection.
2. Keep confirmed available recordings. `--include-unknown-availability` explicitly permits null availability; false is always excluded.
3. Score best positive-centroid cosine affinity, subtract half of nonnegative negative-centroid affinity, and add +0.05 for an unseen recording.
4. Greedily select by maximum marginal relevance: `relevance_weight * base_score - (1-relevance_weight) * nonnegative_redundancy`. Default relevance weight is 0.8. Cap each primary artist to two results and each known recording group to one. Stable IDs resolve score ties. Return fewer results when constraints exhaust the pool; do not silently relax them.

Each recommendation contains the original recording, rank, score and structured reason contributions. The numeric `value` entries sum to the selected score. Positive similarity also carries its raw cosine and matched centroid index. Scores and centroids are **not probabilities**, and artist matching currently uses normalized primary-artist text, not a verified global artist identity.

Candidate generation belongs to `music-search`; catalog identity belongs to `music-catalog`. Profile weights already affect taste-cluster construction; this initial ranking uses each positive cluster's best affinity to preserve niche interests. There is no claim of a learned optimal ranking or measured human satisfaction.

`--output` publishes finite JSON atomically and refuses existing files/symlinks; use `--force` to explicitly overwrite an ordinary output file. Errors exit 2 on stderr. Run the checks in [CONTRIBUTING.md](CONTRIBUTING.md). Tests exercise exclusions, cross-space errors, diversity, duplicate groups, deterministic ranking, reason arithmetic and CLI behavior.

Code is **AGPL-3.0-or-later**, synthetic examples CC0-1.0; no weights, audio or private histories are distributed. Initial implementation is AI-assisted and behaviorally tested, not a validated personalized recommender.

Input envelopes/records require an explicit compatible `schema_version` (major 1); additive minor versions and unknown optional fields are tolerated. Malformed or future-major data is rejected before use.

See [initial verification evidence](docs/validation.md) for the exact local checks and their limits.
