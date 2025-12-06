import sys
import heapq

# ----- Pace model (same as level 3, reused for X and Y) -----

PACELIST = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
P_TO_IDX = {p: i for i, p in enumerate(PACELIST)}

# Adjacency of paces (each edge = one allowed accel/decel step)
ADJ = {p: [p] for p in PACELIST}


def _add_edge(a, b):
    if b not in ADJ[a]:
        ADJ[a].append(b)
    if a not in ADJ[b]:
        ADJ[b].append(a)


# From the problem slide for level 3:
# -1 ⇆ -2 ⇆ -3 ⇆ -4 ⇆ -5 ⇆ 0 ⇄ 5 ⇄ 4 ⇄ 3 ⇄ 2 ⇄ 1
_add_edge(0, 5)
_add_edge(0, -5)
_add_edge(5, 4)
_add_edge(4, 3)
_add_edge(3, 2)
_add_edge(2, 1)
_add_edge(-5, -4)
_add_edge(-4, -3)
_add_edge(-3, -2)
_add_edge(-2, -1)


# ----- Validation / simulation -----

def simulate_and_check(seq, target, time_limit):
    """
    Validate a candidate 1D sequence of paces for a single axis.

    Checks:
      - sequence not empty
      - all paces are legal values
      - first and last pace are 0
      - consecutive paces follow the adjacency graph (1 accel/decel step)
      - simulated time never exceeds time_limit
      - final position == target
    """
    assert seq, "Empty sequence is not allowed"

    # Start/end with 0 as required by the problem statement
    assert seq[0] == 0, f"First pace must be 0, got {seq[0]}"
    assert seq[-1] == 0, f"Last pace must be 0, got {seq[-1]}"

    pos = 0
    time = 0
    prev_p = None

    for p in seq:
        # p must be in allowed set
        assert p in P_TO_IDX, f"Illegal pace value {p}"

        # accel/decel rule: must follow adjacency graph
        if prev_p is not None:
            assert p in ADJ[prev_p], f"Invalid accel/decel: {prev_p} -> {p}"

        # apply movement/time rules
        if p > 0:
            pos += 1
            time += p
        elif p < 0:
            pos -= 1
            time += -p
        else:
            time += 1  # pace 0: wait 1 unit of time

        # must not exceed time limit at any point
        assert time <= time_limit, (
            f"Time limit exceeded: time {time}, limit {time_limit}"
        )

        prev_p = p

    # end conditions
    assert pos == target, f"Final position {pos} != target {target}"


# ----- 1D solver (for a single axis) -----

def solve_axis(target, time_limit):
    """
    Find a minimal-time sequence of paces that:
      - starts at position 0, pace 0
      - ends at position `target`, pace 0
      - respects the accel/decel adjacency
      - stays within `time_limit`
    Returns the sequence of paces as a list of ints.
    """

    INF = 10 ** 18

    # you can never get farther than time_limit in abs(position)
    max_pos = max(time_limit, abs(target))
    size = 2 * max_pos + 1
    offset = max_pos

    dist = [[INF] * len(PACELIST) for _ in range(size)]
    parent = [[None] * len(PACELIST) for _ in range(size)]

    idx0 = P_TO_IDX[0]
    start_pos_index = 0 + offset

    # First pace must be 0: apply it once (wait 1 unit of time, no movement)
    initial_time = 1
    if initial_time > time_limit:
        # No legal sequence can even do the initial "0"
        return None

    dist[start_pos_index][idx0] = initial_time
    parent[start_pos_index][idx0] = None
    heap = [(initial_time, start_pos_index, idx0)]

    goal = None

    # If target is at 0, we already have a valid sequence: [0]
    if target == 0:
        goal = (start_pos_index, idx0)
    else:
        while heap:
            t, pi, vi = heapq.heappop(heap)
            if t != dist[pi][vi]:
                continue

            pos = pi - offset
            pace = PACELIST[vi]

            if pos == target and pace == 0:
                goal = (pi, vi)
                break

            if t >= time_limit:
                continue

            for newp in ADJ[pace]:
                new_idx = P_TO_IDX[newp]
                pos2 = pos
                t2 = t

                if newp > 0:
                    pos2 += 1
                    t2 += newp
                elif newp < 0:
                    pos2 -= 1
                    t2 += -newp
                else:
                    t2 += 1  # pace 0: cost 1 time

                if t2 > time_limit:
                    continue
                if abs(pos2) > max_pos:
                    continue

                pi2 = pos2 + offset
                if t2 < dist[pi2][new_idx]:
                    dist[pi2][new_idx] = t2
                    parent[pi2][new_idx] = (pi, vi)
                    heapq.heappush(heap, (t2, pi2, new_idx))

    if goal is None:
        return None

    # Reconstruct sequence
    pi, vi = goal
    seq = []
    cur = (pi, vi)
    while cur is not None:
        cpi, cvi = cur
        seq.append(PACELIST[cvi])
        cur = parent[cpi][cvi]
    seq.reverse()

    # Strict validation
    simulate_and_check(seq, target, time_limit)

    return seq


# ----- Main: 2D level-4 solver -----

def main():
    data = sys.stdin.read().strip().splitlines()
    if not data:
        return

    n = int(data[0].strip())
    out_lines = []

    for i in range(1, n + 1):
        line = data[i].strip()
        if not line:
            continue

        # line format: "X,Y T"
        pos_part, t_part = line.split()
        x_str, y_str = pos_part.split(',')

        x_target = int(x_str)
        y_target = int(y_str)
        time_limit = int(t_part)

        x_seq = solve_axis(x_target, time_limit)
        y_seq = solve_axis(y_target, time_limit)

        # According to the problem statement, time limit is chosen such that
        # an optimal solution exists, but we keep checks strict:
        assert x_seq is not None, f"No valid sequence for X={x_target}, T={time_limit}"
        assert y_seq is not None, f"No valid sequence for Y={y_target}, T={time_limit}"

        # Additional strictness: both axes individually fit into the given time limit
        # (already ensured by solve_axis + validation, but we assert anyway)
        # recompute times quickly:
        def axis_time(seq):
            t = 0
            for p in seq:
                if p == 0:
                    t += 1
                else:
                    t += abs(p)
            return t

        tx = axis_time(x_seq)
        ty = axis_time(y_seq)
        assert tx <= time_limit, f"X sequence exceeds time limit: {tx} > {time_limit}"
        assert ty <= time_limit, f"Y sequence exceeds time limit: {ty} > {time_limit}"

        out_lines.append(" ".join(str(p) for p in x_seq))
        out_lines.append(" ".join(str(p) for p in y_seq))

        # Optional blank line between test cases (allowed by problem statement)
        # Comment out the next line if you prefer no blank lines:
        # out_lines.append("")

    # If we added blank lines, we might have an extra at the end; harmless but we
    # strip trailing whitespace just in case.
    sys.stdout.write("\n".join(line for line in out_lines if line is not None))


if __name__ == "__main__":
    main()
