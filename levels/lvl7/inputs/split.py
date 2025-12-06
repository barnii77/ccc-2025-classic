#!/usr/bin/env python3
import os
import sys

CHUNK_SIZE = 1024 * 1024  # 1 MB chunks for copying

def split_file(path):
    if not os.path.isfile(path):
        print(f"Error: {path} is not a file.")
        sys.exit(1)

    file_size = os.path.getsize(path)
    if file_size == 0:
        print("Error: File is empty.")
        sys.exit(1)

    # Compute sizes of the 3 parts
    base_size = file_size // 3
    remainder = file_size % 3
    part_sizes = [
        base_size + (1 if i < remainder else 0)
        for i in range(3)
    ]

    print(f"Input file size: {file_size} bytes")
    print(f"Part sizes: {part_sizes[0]}, {part_sizes[1]}, {part_sizes[2]}")

    dirname, filename = os.path.split(path)
    part_paths = [
        os.path.join(dirname, f"{filename}.part{i+1}")
        for i in range(3)
    ]

    with open(path, "rb") as src:
        for idx, part_size in enumerate(part_sizes):
            out_path = part_paths[idx]
            bytes_written = 0

            with open(out_path, "wb") as dst:
                while bytes_written < part_size:
                    to_read = min(CHUNK_SIZE, part_size - bytes_written)
                    chunk = src.read(to_read)
                    if not chunk:
                        break  # should not happen if sizes are correct
                    dst.write(chunk)
                    bytes_written += len(chunk)

            print(f"Wrote {bytes_written} bytes to {out_path}")

    print("Done.")

def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <file_to_split>")
        sys.exit(1)

    split_file(sys.argv[1])

if __name__ == "__main__":
    main()
