#!/usr/bin/env python3
import os
import sys

CHUNK_SIZE = 1024 * 1024  # 1 MB

def join_files(part1, part2, part3, output_path):
    parts = [part1, part2, part3]

    for p in parts:
        if not os.path.isfile(p):
            print(f"Error: {p} does not exist or is not a file.")
            sys.exit(1)

    total_size = sum(os.path.getsize(p) for p in parts)
    print(f"Total size of parts: {total_size} bytes")

    with open(output_path, "wb") as dst:
        for p in parts:
            print(f"Appending {p}...")
            with open(p, "rb") as src:
                while True:
                    chunk = src.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    dst.write(chunk)

    print(f"Done. Reconstructed file: {output_path}")

def main():
    if len(sys.argv) != 5:
        print(f"Usage: {sys.argv[0]} <part1> <part2> <part3> <output_file>")
        sys.exit(1)

    part1, part2, part3, output_path = sys.argv[1:]
    join_files(part1, part2, part3, output_path)

if __name__ == "__main__":
    main()
