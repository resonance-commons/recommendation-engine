# Recommendation Engine

Deterministic, explainable local ranking for [Resonance Commons](https://github.com/resonance-commons). Version 0.2.1 consumes a compatible taste profile and candidate recordings, applies explicit exclusions and availability, then diversifies the resulting list. It performs no network calls, account access or model training.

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
3. Assign each candidate to its closest positive taste center. Normalize the centers' evidence weights and allocate each next list position to the feasible center with the largest deficit against its target share. These weights carry the temporal decay already applied by taste-profile; an old isolated like therefore cannot regain equal influence by forming its own center.
4. Within that center, score positive cosine affinity, subtract half of nonnegative negative-centroid affinity, and add +0.05 for an unseen recording.
5. Greedily select within the chosen center by maximum marginal relevance: `relevance_weight * base_score - (1-relevance_weight) * nonnegative_redundancy`. Default relevance weight is 0.8. Cap each primary artist to two results and each known recording group to one. Stable IDs resolve score ties. Return fewer results when constraints exhaust the pool; do not silently relax them.

Each recommendation contains the original recording, rank, score and structured reason contributions. The numeric `value` entries sum to the selected score. Positive similarity also carries its raw cosine, matched centroid index and normalized centroid weight. Allocation counts and policy identity are included in diagnostics/policy. Scores describe the MMR decision within a taste center; rank additionally includes weighted taste allocation, so raw scores need not decrease monotonically down the list. Scores and centroids are **not probabilities**, and artist matching currently uses normalized primary-artist text, not a verified global artist identity.

Candidate generation belongs to `music-search`; catalog identity belongs to `music-catalog`. Positive profile weights now affect both taste-cluster construction and the final list's allocation. A minority interest retains its proportional share when candidates and artist/identity constraints permit it. Unavailable/exhausted centers do not force a constraint relaxation. The engine uses the supplied profile snapshot; aging raw events and choosing the half-life belong to taste-profile. There is no claim of a learned optimal ranking or measured human satisfaction.

`--output` publishes finite JSON atomically and refuses existing files/symlinks; use `--force` to explicitly overwrite an ordinary output file. Errors exit 2 on stderr. Run the checks in [CONTRIBUTING.md](CONTRIBUTING.md). Tests exercise exclusions, cross-space errors, diversity, duplicate groups, deterministic ranking, reason arithmetic and CLI behavior.

Code is **AGPL-3.0-or-later**, synthetic examples CC0-1.0; no weights, audio or private histories are distributed. Initial implementation is AI-assisted and behaviorally tested, not a validated personalized recommender.

Input envelopes/records require an explicit compatible `schema_version` (major 1); additive minor versions and unknown optional fields are tolerated. Malformed or future-major data is rejected before use.

See [initial verification evidence](docs/validation.md) for the exact local checks and their limits.

## Performance in 0.2.1

Diversification updates one cached redundancy maximum per candidate using a NumPy matrix-vector operation after each selection. Each candidate/selected pair is evaluated once; no all-pairs matrix is built. Recency-weighted allocation, artist/group constraints, score explanations and public schemas are preserved. Existing profiles/candidates remain usable, with no audio reanalysis or data migration. Floating-point values can differ at numerical roundoff from scalar kernels. See [performance evidence and reproduction](docs/performance.md) for measurements and limits.

## Changes in 0.2.0

Version 0.1 gave each taste center equal opportunity regardless of its evidence weight. Version 0.2 uses recency-weighted list allocation before MMR within each center. For example, supplied shares 80%/20% target roughly eight/two positions in a ten-item list when both pools are feasible. A very small old-interest share can receive no position in a short list. Shares are not preference probabilities and may be adjusted by availability, artist caps and duplicate groups.

Input/output schemas remain 1.x-compatible; `centroid_weight`, `policy.taste_allocation`, `policy.positive_centroid_weights`, `policy.profile_as_of` and `diagnostics.taste_allocations` are additive. The numerical/ranking policy changes, so old recommendation snapshots should be regenerated. Existing profiles and compatible indexes do not require new audio analysis. This is a deterministic heuristic change, not a claim of improved human relevance.
