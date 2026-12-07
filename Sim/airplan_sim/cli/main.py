"""Command-line entry point for the simulation framework (Step 0 skeleton).

The subcommands are placeholders; business logic lands in later steps.
"""

from __future__ import annotations

import argparse

COMMANDS = ("run", "train", "eval", "replay", "inspect", "bench")
__version__ = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airplan",
        description="micro150 simulation CLI (Step 0 skeleton)",
    )
    parser.add_argument("--version", action="version", version=f"airplan {__version__}")
    subparsers = parser.add_subparsers(dest="command")
    for name in COMMANDS:
        subparsers.add_parser(name, help=f"{name} (not implemented in Step 0)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    parser.error(f"command {args.command!r} is not implemented in Step 0")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
