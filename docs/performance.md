# Recommendation performance

Version 0.2.1 preserves the 0.2.0 recency-weighted deficit allocation and MMR policy. The previous loop reevaluated each candidate's similarity with every previous selection at every step. The new implementation retains its maximum nonnegative redundancy and updates it once against the newly selected vector. Active masks remove selected groups and saturated artists before choosing the next feasible taste center. Candidates are ordered by stable recording ID before native score selection to preserve exact score tie behavior.

For C validated candidates, D dimensions and K requested positions, redundancy work falls from O(CDK²) to O(CDK). Input validation/initial affinity scoring is unchanged. Normalized candidate vectors occupy O(CD), with O(C) selection arrays and artist/group membership maps; no extra contiguous vector copy or C×C similarity matrix is built. The membership maps/arrays modestly increase working memory while eliminating repeated calculations and scalar clipping calls. Candidate generation remains the search component's responsibility; passing an entire global catalogue to the reranker is unnecessary.

Pairwise dot products deliberately retain the original NumPy kernel. A first matrix-vector version passed on arm64 but Linux CI exposed different rounding of an exact cancellation, changing an ID tie in a zero-relevance case. Keeping pairwise dots and vectorizing clipping, maximum updates and selection fixes that regression without weakening the golden tests. This is a compatibility tradeoff, not an interchangeable arithmetic refactor.

## Measured evidence

Captured locally on 2026-12-18: CPython 3.12.14, NumPy 2.5.5, Darwin arm64, 18 reported CPUs, native thread limits set to one. Baseline source: `da5fe135` (0.2.0). The same synthetic generator, profile, candidate set, script and environment were used before/after. There is one warmup and seven sequential calls per case, including public input validation. Input generation is excluded. Memory is the `tracemalloc` peak during a separate untimed call, excluding existing inputs; it is not total process RSS.

| Synthetic candidates, 12 dimensions, K=20 | Median before | Median after | Speedup | Traced peak before | Traced peak after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 600 | 167.36 ms | 10.64 ms | 15.7× | 0.39 MiB | 0.46 MiB |
| 3,000 | 900.93 ms | 52.49 ms | 17.2× | 2.15 MiB | 2.33 MiB |

Selected ID hashes agree before/after for both cases. Raw samples, environment, sample p95 and checksums are in [before.json](benchmarks/before.json) and [after.json](benchmarks/after.json). These local synthetic microbenchmarks do not establish human relevance or concurrent service capacity. Seven samples do not establish a production p95 guarantee.

Twenty-four golden cases captured from the previous public API cover 3/12/128 dimensions, repeated vectors and exact ties, negative evidence, availability, artist caps, duplicate/excluded groups, pool exhaustion and relevance weights 0 through 1. Tests require identical selected IDs, policy/diagnostics and score/reason agreement within 1e-12. Native kernels may differ at floating-point roundoff across platforms; bit-for-bit floating-point identity is not a compatibility guarantee.

## Reproduce

From this standalone repository:

```sh
uv sync --locked --dev
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --locked python benchmarks/ranking.py --output /tmp/recommendation-benchmark.json
```

The output path must not exist. Use `--sizes`, `--dimensions`, `--top-k` and `--repeats` to vary the workload. To compare with 0.2.0, run this same script against a separate checkout/environment at `da5fe135`; the script uses the unchanged public API. Golden fixtures must not be regenerated from an optimized implementation merely to make a failing compatibility test pass.

Python remains responsible for policy and validation; NumPy owns numerical arithmetic. No additional runtime dependency, service, model or language is introduced. Before designing a shared online service, benchmark the intended end-to-end workload and concurrency, including retrieval, profile freshness, storage, CPU/thread budgets and failure handling. The local explorer remains a local snapshot application.
