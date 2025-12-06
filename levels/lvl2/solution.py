import sys


def main():
    lines = sys.stdin.read().strip().splitlines()
    if not lines:
        return

    # First line: number of sequences
    N = int(lines[0].split()[0])
    results = []

    idx = 1
    seq_count = 0

    # Process exactly N non-empty sequence lines
    while seq_count < N and idx < len(lines):
        line = lines[idx].strip()
        idx += 1
        if not line:
            continue

        paces = list(map(int, line.split()))
        position = 0
        time = 0

        for p in paces:
            if p > 0:
                position += 1  # move forward 1 unit of space
                time += p  # takes p units of time
            elif p < 0:
                position -= 1  # move backward 1 unit of space
                time += -p  # takes |p| units of time
            else:
                # p == 0: no movement, but takes 1 unit of time
                time += 1

            # Note: starting at position 0 and time 0 is implicit

        results.append(f"{position} {time}")
        seq_count += 1

    sys.stdout.write("\n".join(results))


if __name__ == "__main__":
    main()
