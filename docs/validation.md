# Initial local verification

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
