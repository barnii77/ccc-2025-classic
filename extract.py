#!/usr/bin/env python3
"""
pdf_to_text.py

Extract text from a PDF file with decent layout preservation using PyMuPDF.

Usage:
    python pdf_to_text.py [input.pdf] [--output output.txt] [--mode text|blocks]

- input.pdf (optional):
    Path to the input PDF.
    If omitted, the script searches for the highest-numbered `levels/lvl{n}` folder
    and uses the first existing `levels/lvl{n}/inputs/Level {n}.pdf` going downward.

- --output:
    Path to the output text file.
    * If input.pdf is given: default is input name with .txt.
    * If input.pdf is omitted (level mode): default is
      `levels/lvl{n}/inputs/level_extracted.txt` for the selected level.

- --mode:
    text   -> Simple flowing text (good general default).
    blocks -> Text grouped in blocks with basic layout preservation.
"""

import argparse
import os
import re
import sys
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    print("Error: PyMuPDF is not installed. Install it with:\n\n    pip install pymupdf\n")
    sys.exit(1)


def extract_text_simple(doc):
    """Extract text from the PDF using the 'text' mode (simple flowing text)."""
    parts = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")  # line-based text
        parts.append(f"--- Page {page_num + 1} ---\n{text.strip()}\n")
    return "\n".join(parts)


def extract_text_blocks(doc):
    """
    Extract text grouped by blocks.

    This preserves some layout (e.g. columns) better than plain 'text',
    because it works on a block level with coordinates.
    """
    parts = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        blocks = page.get_text("blocks")  # list of (x0, y0, x1, y1, text, block_no, block_type)
        # Sort blocks top-to-bottom, left-to-right
        blocks = sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))

        page_parts = [f"--- Page {page_num + 1} ---"]
        for block in blocks:
            text = block[4].strip()
            if text:
                page_parts.append(text)
        parts.append("\n\n".join(page_parts) + "\n")

    return "\n".join(parts)


def find_latest_level_pdf():
    """
    Search the levels/ directory for lvl{n} folders.

    Behavior:
      - Collect all folders matching levels/lvl{n}.
      - Sort them by n descending.
      - For each n (from highest to lowest), check if
            levels/lvl{n}/inputs/Level {n}.pdf
        exists.
      - Return the first match.

    Returns:
        (n: int, pdf_path: Path, default_output_path: Path)
        or None if no usable level PDF is found.
    """
    base = Path("levels")
    if not base.is_dir():
        return None

    lvl_pattern = re.compile(r"lvl(\d+)$", re.IGNORECASE)
    levels_found = []

    for child in base.iterdir():
        if child.is_dir():
            m = lvl_pattern.fullmatch(child.name)
            if m:
                n = int(m.group(1))
                levels_found.append((n, child))

    if not levels_found:
        return None

    # Sort by n descending so we try highest level first
    levels_found.sort(key=lambda x: x[0], reverse=True)

    for n, lvl_dir in levels_found:
        inputs_dir = lvl_dir / "inputs"
        pdf_path = inputs_dir / f"Level {n}.pdf"
        if pdf_path.is_file():
            default_output_path = inputs_dir / "level_extracted.txt"
            return n, pdf_path, default_output_path

    # We had lvl{n} directories, but none had the expected PDF
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="Extract text from a PDF file.")
    parser.add_argument(
        "input_pdf",
        nargs="?",
        help=(
            "Path to the input PDF file. "
            "If omitted, uses the latest usable levels/lvl{n}/inputs/Level {n}.pdf."
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        help=(
            "Path to the output text file. "
            "Default: if input_pdf is provided -> input name with .txt; "
            "otherwise -> levels/lvl{n}/inputs/level_extracted.txt."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["text", "blocks"],
        default="text",
        help=(
            "Extraction mode:\n"
            "  text   -> flowing text (default)\n"
            "  blocks -> group text in layout-aware blocks"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine input and default output based on whether input_pdf is given
    if args.input_pdf is not None:
        # Explicit PDF path provided
        input_path = Path(args.input_pdf)
        if not input_path.is_file():
            print(f"Error: file not found: {input_path}")
            sys.exit(1)

        if args.output:
            output_path = Path(args.output)
        else:
            base = input_path.with_suffix("")
            output_path = base.with_suffix(".txt")
    else:
        # No PDF path provided: use latest usable levels/lvl{n}/inputs/Level {n}.pdf
        level_info = find_latest_level_pdf()
        if level_info is None:
            print(
                "Error: No input PDF provided and could not find a usable level PDF.\n"
                "Searched for: levels/lvl{n}/inputs/Level {n}.pdf (highest n downwards)."
            )
            sys.exit(1)

        n, input_path, default_output_path = level_info
        print(f"No input PDF provided. Using level: lvl{n} -> {input_path}")

        if args.output:
            output_path = Path(args.output)
        else:
            output_path = default_output_path

    # Open PDF
    try:
        doc = fitz.open(input_path)
    except Exception as e:
        print(f"Error opening PDF '{input_path}': {e}")
        sys.exit(1)

    # Extract text
    if doc.page_count == 0:
        print("Warning: PDF has no pages. Output will be empty.")
        extracted_text = ""
    else:
        if args.mode == "blocks":
            extracted_text = extract_text_blocks(doc)
        else:
            extracted_text = extract_text_simple(doc)

    # Write output
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", errors="replace") as f:
            f.write(extracted_text)
    except Exception as e:
        print(f"Error writing output file '{output_path}': {e}")
        sys.exit(1)

    print(f"Text extracted to: {output_path}")


if __name__ == "__main__":
    main()
