# Local verification

## Initial implementation

Verified on 2026-12-18 using CPython 3.12.14, uv 0.12.15 and NumPy 2.5.5 in this repository's independent virtual environment.

- `uv sync --dev`: resolved and installed this component and its public dependencies; committed `uv.lock` uses public PyPI.
- `uv run --locked ruff check .`: passed.
- `uv run --locked ruff format --check .`: passed.
- `uv run --locked pytest -q`: **7 tests passed**.
- `uv build --wheel`: built `dist/recommendation_engine-0.1.0-py3-none-any.whl`.
- The built wheel's CLI `--help` was run from `/tmp` with `uv run --no-project --python 3.12 --with WHEEL recommendation-engine --help`; exit 0, with no sibling checkout required.

Evidence is synthetic behavioral and packaging verification. No real-world preference-quality, held-out listening, platform-wide support or GitHub Actions result is claimed here. Initial implementation and tests were AI-assisted; the local checks above were actually executed.

The review regression excludes known seed/disliked group aliases even when the original seed rows are absent from search candidates.

## Temporal allocation regression (0.2.0)

Before the change, the new synthetic old/recent and 80%/20% allocation cases both failed: an almost weightless ten-year-old center could win by recording-ID tie order. With weighted allocation, all 10 behavioral tests pass, including preservation of artist/source/duplicate constraints and scale-invariant shares. The 180-day aging formula remains in the independently tested taste-profile producer. This evidence is behavioral and synthetic, not a user-preference benchmark.

## Performance update 0.2.1

The complete local suite passes 34 tests, including 24 golden policy cases captured from 0.2.0 before optimization (3/12/128 dimensions). The temporal, artist, identity, availability and explanation tests remain in the suite. Ruff lint/format checks and the wheel build also pass. The [synthetic benchmark](performance.md) records before/after samples and the vectorization memory tradeoff; no human relevance or concurrent service capacity is claimed. This update is AI-assisted.

The same 34 tests also pass against the built 0.2.1 wheel in an isolated environment with NumPy 1.26.4, covering the supported lower dependency series as well as the locked NumPy 2.5.5 environment.
