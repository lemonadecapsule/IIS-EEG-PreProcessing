# -*- coding: utf-8 -*-
"""
Convert MNE FIF files to EDF.

Examples
--------
Single file:
    python scripts/preprocessing/convert_fif_to_edf.py ^
        --input D:\\data\\sub-01_raw.fif ^
        --output D:\\data\\sub-01_raw.edf ^
        --overwrite

Batch directory:
    python scripts/preprocessing/convert_fif_to_edf.py ^
        --input D:\\data\\fif ^
        --output D:\\data\\edf ^
        --recursive ^
        --overwrite

Notes
-----
MNE writes EDF through the optional "edfio" package. If conversion fails with a
missing dependency error, install it in the active environment:
    pip install edfio
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

import mne


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert one FIF file or a directory of FIF files to EDF."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input .fif file or directory containing .fif files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help=(
            "Output .edf file for single-file mode, or output directory for "
            "directory mode."
        ),
    )
    parser.add_argument(
        "--pattern",
        default="*.fif",
        help="Glob pattern used in directory mode. Default: *.fif",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search input directory recursively.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing EDF files.",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Load FIF data into memory before exporting. Useful for some files.",
    )
    parser.add_argument(
        "--physical-range",
        default="auto",
        choices=["auto", "channelwise"],
        help=(
            "EDF physical range handling passed to mne.export.export_raw. "
            "Default: auto."
        ),
    )
    return parser.parse_args()


def find_fif_files(input_dir: Path, pattern: str, recursive: bool) -> List[Path]:
    iterator: Iterable[Path]
    if recursive:
        iterator = input_dir.rglob(pattern)
    else:
        iterator = input_dir.glob(pattern)
    return sorted(path for path in iterator if path.is_file())


def output_path_for(input_path: Path, input_root: Path, output_root: Path) -> Path:
    rel_path = input_path.relative_to(input_root)
    return output_root / rel_path.with_suffix(".edf")


def convert_one(
    input_path: Path,
    output_path: Path,
    overwrite: bool,
    preload: bool,
    physical_range: str,
) -> None:
    if output_path.exists() and not overwrite:
        print(f"[SKIP] Exists: {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[READ] {input_path}")
    raw = mne.io.read_raw_fif(input_path, preload=preload, verbose="ERROR")

    print(f"[WRITE] {output_path}")
    try:
        mne.export.export_raw(
            output_path,
            raw,
            fmt="edf",
            physical_range=physical_range,
            overwrite=overwrite,
            verbose="ERROR",
        )
    except ImportError as exc:
        raise RuntimeError(
            "EDF export requires the optional MNE dependency 'edfio'. "
            "Install it in this environment, for example: pip install edfio"
        ) from exc


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if input_path.is_file():
        if input_path.suffix.lower() != ".fif":
            raise ValueError(f"Input file is not a .fif file: {input_path}")
        if output_path.suffix.lower() != ".edf":
            output_path = output_path / input_path.with_suffix(".edf").name
        convert_one(
            input_path=input_path,
            output_path=output_path,
            overwrite=args.overwrite,
            preload=args.preload,
            physical_range=args.physical_range,
        )
        print("[DONE] converted 1 file")
        return

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    fif_files = find_fif_files(input_path, args.pattern, args.recursive)
    if not fif_files:
        raise FileNotFoundError(
            f"No FIF files found in {input_path} with pattern {args.pattern!r}"
        )

    converted = 0
    for fif_file in fif_files:
        edf_path = output_path_for(fif_file, input_path, output_path)
        convert_one(
            input_path=fif_file,
            output_path=edf_path,
            overwrite=args.overwrite,
            preload=args.preload,
            physical_range=args.physical_range,
        )
        converted += 1

    print(f"[DONE] converted {converted} file(s)")


if __name__ == "__main__":
    main()
