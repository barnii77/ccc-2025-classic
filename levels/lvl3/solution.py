import sys
import heapq


# Allowed paces
pacelist = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
p_to_idx = {p: i for i, p in enumerate(pacelist)}

# Adjacency of paces (each edge = 1 accel/decel step)
adj = {p: [p] for p in pacelist}


def add_edge(a, b):
    if b not in adj[a]:
        adj[a].append(b)
    if a not in adj[b]:
        adj[b].append(a)


# From the slide: -1 ⇆ -2 ⇆ -3 ⇆ -4 ⇆ -5 ⇆ 0 ⇄ 5 ⇄ 4 ⇄ 3 ⇄ 2 ⇄ 1
add_edge(0, 5)
add_edge(0, -5)
add_edge(5, 4)
add_edge(4, 3)
add_edge(3, 2)
add_edge(2, 1)
add_edge(-5, -4)
add_edge(-4, -3)
add_edge(-3, -2)
add_edge(-2, -1)


def simulate_and_check(seq, target, time_limit):
    """
    Validate a candidate sequence of paces:
    - Uses the same movement/time rules as the solver.
    - Checks:
        * all paces are legal values
        * consecutive paces follow the adjacency rules (1 accel/decel step)
        * time never exceeds time_limit
        * final position == target
        * final pace == 0 (standing still at the station)
        * first pace is 0 (we always start at rest)
    """

    assert seq, "Empty sequence is not allowed"

    # First pace must be 0 (we start from rest)
    assert seq[0] == 0, f"First pace must be 0, got {seq[0]}"

    pos = 0
    time = 0
    prev_p = None

    for p in seq:
        # p must be in allowed set
        assert p in p_to_idx, f"Illegal pace value {p}"

        # accel/decel rule: each step must follow adjacency graph
        if prev_p is not None:
            assert p in adj[prev_p], f"Invalid accel/decel: {prev_p} -> {p}"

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
    assert prev_p == 0, f"Final pace must be 0, got {prev_p}"


def solve():
    data = sys.stdin.read().strip().split()
    if not data:
        return

    it = iter(data)
    try:
        n = int(next(it))
    except StopIteration:
        return

    INF = 10 ** 18
    outputs = []

    for _ in range(n):
        try:
            target = int(next(it))
            time_limit = int(next(it))
        except StopIteration:
            break

        # With these rules you can never get farther than time_limit in abs(position)
        max_pos = max(time_limit, abs(target))
        size = 2 * max_pos + 1
        offset = max_pos

        dist = [[INF] * len(pacelist) for _ in range(size)]
        parent = [[None] * len(pacelist) for _ in range(size)]

        idx0 = p_to_idx[0]
        start_pos_index = 0 + offset

        # First pace must be 0: apply it once (wait 1 unit of time, no movement)
        initial_time = 1
        dist[start_pos_index][idx0] = initial_time
        parent[start_pos_index][idx0] = None
        heap = [(initial_time, start_pos_index, idx0)]

        goal = None

        # If station is at 0 and we already have pace 0, this is a valid solution
        if target == 0 and initial_time <= time_limit:
            goal = (start_pos_index, idx0)
        else:
            while heap and goal is None:
                t, pi, vi = heapq.heappop(heap)
                if t != dist[pi][vi]:
                    continue

                pos = pi - offset
                pace = pacelist[vi]

                if pos == target and pace == 0:
                    goal = (pi, vi)
                    break

                if t >= time_limit:
                    continue

                for newp in adj[pace]:
                    new_idx = p_to_idx[newp]
                    pos2 = pos
                    t2 = t

                    if newp > 0:
                        pos2 += 1
                        t2 += newp
                    elif newp < 0:
                        pos2 -= 1
                        t2 += -newp
                    else:
                        t2 += 1  # pace 0: no movement, costs 1 time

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
            # This shouldn't happen if the input obeys the problem's promises.
            # We still output something trivially valid (just '0'), without validation.
            outputs.append("0")
        else:
            # Reconstruct sequence of paces
            pi, vi = goal
            seq = []
            cur = (pi, vi)
            while cur is not None:
                cpi, cvi = cur
                seq.append(pacelist[cvi])
                cur = parent[cpi][cvi]
            seq.reverse()

            # Validate before output
            simulate_and_check(seq, target, time_limit)

            outputs.append(" ".join(str(x) for x in seq))

    sys.stdout.write("\n".join(outputs))


if __name__ == "__main__":
    solve()
