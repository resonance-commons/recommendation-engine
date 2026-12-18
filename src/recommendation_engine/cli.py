"""Local preference and diversity ranking without network calls."""

import argparse
import sys

from ._common import read_json, write_json
from .ranking import recommend


def main():
    parser = argparse.ArgumentParser(description="Explainable local music recommendations")
    commands = parser.add_subparsers(dest="command", required=True)
    rank = commands.add_parser("recommend")
    rank.add_argument("--profile", required=True)
    rank.add_argument("--candidates", required=True)
    rank.add_argument("--top-k", type=int, default=20)
    rank.add_argument("--relevance-weight", type=float, default=0.8)
    rank.add_argument("--max-per-artist", type=int, default=2)
    rank.add_argument("--include-unknown-availability", action="store_true")
    rank.add_argument("--output", "-o")
    rank.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        result = recommend(
            read_json(args.profile),
            read_json(args.candidates),
            top_k=args.top_k,
            relevance_weight=args.relevance_weight,
            max_per_artist=args.max_per_artist,
            include_unknown_availability=args.include_unknown_availability,
        )
        write_json(result, args.output, force=args.force)
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        print(f"recommendation-engine: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
