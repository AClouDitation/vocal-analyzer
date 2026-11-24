"""Command-line interface for vocal-analyzer."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from vocal_analyzer import __version__
from vocal_analyzer.registers import REGISTER_INFO, VocalRegister


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vocal-analyzer",
        description="Analyze vocal recordings to identify singing registers.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--list-registers",
        action="store_true",
        help="List all supported vocal registers and exit.",
    )
    parser.add_argument(
        "audio_path",
        nargs="?",
        type=Path,
        help="Path to an audio recording to analyze (pipeline coming soon).",
    )
    return parser


def format_register_table() -> str:
    lines = ["Supported vocal registers:"]
    for register in VocalRegister:
        info = REGISTER_INFO[register]
        lines.append(
            f"  - {info.register.value:13s} | {info.zh_name} ({info.en_name}): {info.summary}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_registers:
        print(format_register_table())
        return 0

    if args.audio_path is not None:
        if not args.audio_path.exists():
            parser.error(f"Audio file not found: {args.audio_path}")
        print(f"Audio analysis pipeline is not implemented yet. Received: {args.audio_path}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
