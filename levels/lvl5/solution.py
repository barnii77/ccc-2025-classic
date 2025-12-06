import sys
import heapq  # only used for compatibility; not needed in greedy, but harmless.

# ----- Global pace model (same as before) -----

PACELIST = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
P_TO_IDX = {p: i for i, p in enumerate(PACELIST)}

# Adjacency of paces: each change is at most one "step" in this graph
ADJ = {p: [p] for p in PACELIST}


def _add_edge(a, b):
    if b not in ADJ[a]:
        ADJ[a].append(b)
    if a not in ADJ[b]:
        ADJ[b].append(a)


# From earlier levels:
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


# ----- Strict validation / simulation for full 2D path -----

def simulate_and_check(x_seq, y_seq, target_x, target_y, ast_x, ast_y, time_limit):
    """
    Strictly validate the joint 2D sequence of paces:

      - same length, non-empty
      - all paces legal
      - first and last pace 0 on both axes
      - per-axis accel/decel obeys ADJ
      - time evolution matches the rules:
          * dt_x = 1 if vx == 0 else abs(vx)
          * dt_y = 1 if vy == 0 else abs(vy)
          * dt   = max(dt_x, dt_y)
        and never exceeds time_limit
      - position starts at (0,0) and ends at (target_x, target_y)
      - at every step, position is outside the asteroid safety square:
          NOT (|x-ast_x| <= 2 AND |y-ast_y| <= 2)
    """

    assert x_seq and y_seq, "Sequences must be non-empty"
    assert len(x_seq) == len(y_seq), "X and Y sequences must have equal length"

    # First and last pace must be 0 on each axis
    assert x_seq[0] == 0 and y_seq[0] == 0, \
        f"First paces must be 0, got ({x_seq[0]}, {y_seq[0]})"
    assert x_seq[-1] == 0 and y_seq[-1] == 0, \
        f"Last paces must be 0, got ({x_seq[-1]}, {y_seq[-1]})"

    x = 0
    y = 0
    t = 0

    # initial position must be safe
    assert not (abs(x - ast_x) <= 2 and abs(y - ast_y) <= 2), \
        "Initial position inside asteroid safety area"

    prev_vx = None
    prev_vy = None

    for vx, vy in zip(x_seq, y_seq):
        # Legal paces
        assert vx in P_TO_IDX, f"Illegal X pace: {vx}"
        assert vy in P_TO_IDX, f"Illegal Y pace: {vy}"

        # Accel/decel constraints
        if prev_vx is not None:
            assert vx in ADJ[prev_vx], f"Invalid X accel/decel: {prev_vx} -> {vx}"
        if prev_vy is not None:
            assert vy in ADJ[prev_vy], f"Invalid Y accel/decel: {prev_vy} -> {vy}"

        # Time increment
        dt_x = 1 if vx == 0 else abs(vx)
        dt_y = 1 if vy == 0 else abs(vy)
        dt = max(dt_x, dt_y)
        t += dt

        # Position update (one grid step per axis according to sign)
        dx = 0 if vx == 0 else (1 if vx > 0 else -1)
        dy = 0 if vy == 0 else (1 if vy > 0 else -1)
        x += dx
        y += dy

        # Time limit
        assert t <= time_limit, f"Time limit exceeded: t={t}, limit={time_limit}"

        # Collision check: asteroid safety square radius 2 (Chebyshev)
        assert not (abs(x - ast_x) <= 2 and abs(y - ast_y) <= 2), \
            f"Collision with asteroid at position ({x}, {y})"

        prev_vx, prev_vy = vx, vy

    # Final position
    assert x == target_x and y == target_y, \
        f"Final position ({x}, {y}) != target ({target_x}, {target_y})"


# ----- Cheap greedy "autopilot" solver -----

def heuristic(x, y, vx, vy, t, target_x, target_y, ast_x, ast_y):
    """
    Simple cost function: "fly towards station, stay away from asteroid,
    slow down near target".
    Lower is better.
    """

    dx = target_x - x
    dy = target_y - y

    # Target distance (Chebyshev)
    dist_target = max(abs(dx), abs(dy))

    # Distance from asteroid, avoid being close
    dist_ast = max(1, max(abs(x - ast_x), abs(y - ast_y)))

    # Base: mostly minimize distance to target
    cost = dist_target

    # Repulsion from asteroid
    # The closer to asteroid, the larger 1/dist_ast, the bigger this term.
    cost += 5.0 / dist_ast

    # Near target, penalize high speed to encourage stopping nicely.
    if dist_target <= 10:
        cost += 0.5 * (abs(vx) + abs(vy))

    # Tiny penalty for elapsed time so we don't loiter
    cost += 0.001 * t

    return cost


def solve_case_greedy(target_x, target_y, ast_x, ast_y, time_limit):
    """
    Greedy local controller:
      - start at (0,0) with v=(0,0)
      - we always respect ADJ (accel/decel rule)
      - at each step, we pick the best (nvx,nvy) from ADJ[vx]×ADJ[vy]
        according to the heuristic, ignoring candidates that:
          * would exceed time_limit
          * would enter the asteroid safety square
      - we stop when we reach (target_x,target_y) with v=(0,0),
        or when no move is possible.
    """

    # Initial safety check
    if abs(0 - ast_x) <= 2 and abs(0 - ast_y) <= 2:
        raise AssertionError("Start position is inside asteroid safety area")

    x, y = 0, 0
    vx, vy = 0, 0

    # As in previous levels, we emit an initial "0" step.
    x_seq = [0]
    y_seq = [0]

    t = 1
    if t > time_limit:
        raise AssertionError("Time limit too small even for initial waiting step")

    # visited state -> earliest time reached, to avoid dumb loops
    visited = {}

    while t < time_limit:
        # Check if we reached the station and are standing still
        if x == target_x and y == target_y and vx == 0 and vy == 0:
            break

        state = (x, y, vx, vy)
        if state in visited and visited[state] <= t:
            # We hit a loop or worse; break out
            break
        visited[state] = t

        best_move = None
        best_cost = float("inf")

        for nvx in ADJ[vx]:
            # per-axis time
            dt_x = 1 if nvx == 0 else abs(nvx)
            dx = 0 if nvx == 0 else (1 if nvx > 0 else -1)

            for nvy in ADJ[vy]:
                dt_y = 1 if nvy == 0 else abs(nvy)
                dy = 0 if nvy == 0 else (1 if nvy > 0 else -1)

                dt = max(dt_x, dt_y)
                t2 = t + dt
                if t2 > time_limit:
                    continue

                x2 = x + dx
                y2 = y + dy

                # Avoid asteroid safety square
                if abs(x2 - ast_x) <= 2 and abs(y2 - ast_y) <= 2:
                    continue

                # Score this move
                cost = heuristic(
                    x2, y2, nvx, nvy, t2,
                    target_x, target_y,
                    ast_x, ast_y
                )

                if cost < best_cost:
                    best_cost = cost
                    best_move = (x2, y2, nvx, nvy, dt, t2)

        if best_move is None:
            # No safe or within-time moves available
            break

        x, y, vx, vy, dt, t = best_move
        x_seq.append(vx)
        y_seq.append(vy)

    # Final check: did we reach the station and stand still?
    if not (x == target_x and y == target_y and vx == 0 and vy == 0):
        raise AssertionError(
            f"Greedy failed: ended at ({x},{y}) v=({vx},{vy}) "
            f"in time t={t}, target=({target_x},{target_y})"
        )

    # Strict validation of the produced path
    simulate_and_check(x_seq, y_seq, target_x, target_y, ast_x, ast_y, time_limit)

    return x_seq, y_seq


# ----- Main I/O -----

def main():
    data = sys.stdin.read().strip().splitlines()
    if not data:
        return

    n = int(data[0].strip())
    out_lines = []

    line_idx = 1
    for case_idx in range(1, n + 1):
        # First line: target + time, e.g. "6,0 118"
        target_part, time_part = data[line_idx].strip().split()
        line_idx += 1
        tx_str, ty_str = target_part.split(',')
        target_x = int(tx_str)
        target_y = int(ty_str)
        time_limit = int(time_part)

        # Second line: asteroid position, e.g. "3,0"
        ast_part = data[line_idx].strip()
        line_idx += 1
        ax_str, ay_str = ast_part.split(',')
        ast_x = int(ax_str)
        ast_y = int(ay_str)

        x_seq, y_seq = solve_case_greedy(target_x, target_y, ast_x, ast_y, time_limit)

        out_lines.append(" ".join(str(p) for p in x_seq))
        out_lines.append(" ".join(str(p) for p in y_seq))

        # Tiny progress notification to stderr
        sys.stderr.write(
            f"[approx] Completed greedy path {case_idx}/{n} "
            f"to station ({target_x},{target_y}) with asteroid at ({ast_x},{ast_y}).\n"
        )
        sys.stderr.flush()

    sys.stdout.write("\n".join(out_lines))


if __name__ == "__main__":
    main()





exit()



import sys
import heapq

# ----- Global pace model (same as before) -----

PACELIST = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
P_TO_IDX = {p: i for i, p in enumerate(PACELIST)}

# Adjacency of paces: each change is at most one "step" in this graph
ADJ = {p: [p] for p in PACELIST}


def _add_edge(a, b):
    if b not in ADJ[a]:
        ADJ[a].append(b)
    if a not in ADJ[b]:
        ADJ[b].append(a)


# From the earlier levels:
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


# ----- Validation / simulation for full 2D path -----

def simulate_and_check(x_seq, y_seq, target_x, target_y, ast_x, ast_y, time_limit):
    """
    Strictly validate the joint 2D sequence of paces:

      - same length, non-empty
      - all paces legal
      - first and last pace 0 on both axes
      - per-axis accel/decel obeys ADJ
      - time evolution matches the rule used in the solver:
          * dt_x = 1 if vx == 0 else abs(vx)
          * dt_y = 1 if vy == 0 else abs(vy)
          * dt   = max(dt_x, dt_y)
        and never exceeds time_limit
      - position starts at (0,0) and ends at (target_x, target_y)
      - at every step, position is outside the asteroid safety square:
          max(|x-ast_x|, |y-ast_y|) >= 3
        (i.e. NOT (|x-ast_x| <= 2 and |y-ast_y| <= 2))
    """

    assert x_seq and y_seq, "Sequences must be non-empty"
    assert len(x_seq) == len(y_seq), "X and Y sequences must have equal length"

    # First and last pace must be 0 on each axis
    assert x_seq[0] == 0 and y_seq[0] == 0, \
        f"First paces must be 0, got ({x_seq[0]}, {y_seq[0]})"
    assert x_seq[-1] == 0 and y_seq[-1] == 0, \
        f"Last paces must be 0, got ({x_seq[-1]}, {y_seq[-1]})"

    x = 0
    y = 0
    t = 0

    # initial position must be safe
    assert not (abs(x - ast_x) <= 2 and abs(y - ast_y) <= 2), \
        "Initial position inside asteroid safety area"

    prev_vx = None
    prev_vy = None

    for vx, vy in zip(x_seq, y_seq):
        # Legal paces
        assert vx in P_TO_IDX, f"Illegal X pace: {vx}"
        assert vy in P_TO_IDX, f"Illegal Y pace: {vy}"

        # Accel/decel constraints
        if prev_vx is not None:
            assert vx in ADJ[prev_vx], f"Invalid X accel/decel: {prev_vx} -> {vx}"
        if prev_vy is not None:
            assert vy in ADJ[prev_vy], f"Invalid Y accel/decel: {prev_vy} -> {vy}"

        # Time increment
        dt_x = 1 if vx == 0 else abs(vx)
        dt_y = 1 if vy == 0 else abs(vy)
        dt = max(dt_x, dt_y)
        t += dt

        # Position update (one grid step per axis according to sign)
        dx = 0 if vx == 0 else (1 if vx > 0 else -1)
        dy = 0 if vy == 0 else (1 if vy > 0 else -1)
        x += dx
        y += dy

        # Time limit
        assert t <= time_limit, f"Time limit exceeded: t={t}, limit={time_limit}"

        # Collision check: asteroid must stay outside safety square of radius 2
        # => we must reject positions with |x-ast_x| <= 2 AND |y-ast_y| <= 2
        assert not (abs(x - ast_x) <= 2 and abs(y - ast_y) <= 2), \
            f"Collision with asteroid at position ({x}, {y})"

        prev_vx, prev_vy = vx, vy

    # Final position
    assert x == target_x and y == target_y, \
        f"Final position ({x}, {y}) != target ({target_x}, {target_y})"


# ----- Single-case solver using Dijkstra in (x,y,vx,vy) state space -----

def solve_case(target_x, target_y, ast_x, ast_y, time_limit):
    # Bound the search region generously around start, target, and asteroid
    margin = 5
    M = max(abs(target_x), abs(target_y), abs(ast_x), abs(ast_y)) + margin
    size = 2 * M + 1
    offset = M

    INF = 10 ** 18
    V = len(PACELIST)

    # dist[xi][yi][ivx][ivy] = minimal time to reach that state
    dist = [[[[INF for _ in range(V)] for _ in range(V)]
             for _ in range(size)] for _ in range(size)]
    parent = [[[[None for _ in range(V)] for _ in range(V)]
               for _ in range(size)] for _ in range(size)]

    # Start at (0,0) with v=(0,0). As in previous levels, we first apply pace 0
    # once (wait 1 time unit, no movement).
    start_xi = 0 + offset
    start_yi = 0 + offset
    iv0 = P_TO_IDX[0]

    # Verify initial position is safe
    if abs(0 - ast_x) <= 2 and abs(0 - ast_y) <= 2:
        raise AssertionError("Start position is inside asteroid safety area")

    initial_time = 1
    if initial_time > time_limit:
        raise AssertionError("Time limit too small even for initial waiting step")

    dist[start_xi][start_yi][iv0][iv0] = initial_time
    parent[start_xi][start_yi][iv0][iv0] = None
    heap = [(initial_time, start_xi, start_yi, iv0, iv0)]

    goal_state = None

    while heap:
        t, xi, yi, ivx, ivy = heapq.heappop(heap)
        if t != dist[xi][yi][ivx][ivy]:
            continue
        if t > time_limit:
            continue

        x = xi - offset
        y = yi - offset
        vx = PACELIST[ivx]
        vy = PACELIST[ivy]

        # Check goal: at station with zero velocity on both axes
        if x == target_x and y == target_y and vx == 0 and vy == 0:
            goal_state = (xi, yi, ivx, ivy)
            break

        # Explore neighbors: choose next paces vx', vy'
        for nvx in ADJ[vx]:
            ivx2 = P_TO_IDX[nvx]
            dt_x = 1 if nvx == 0 else abs(nvx)
            dx = 0 if nvx == 0 else (1 if nvx > 0 else -1)

            for nvy in ADJ[vy]:
                ivy2 = P_TO_IDX[nvy]
                dt_y = 1 if nvy == 0 else abs(nvy)
                dy = 0 if nvy == 0 else (1 if nvy > 0 else -1)

                dt = max(dt_x, dt_y)
                t2 = t + dt
                if t2 > time_limit:
                    continue

                x2 = x + dx
                y2 = y + dy

                # Stay within bounding box
                if not (-M <= x2 <= M and -M <= y2 <= M):
                    continue

                # Collision check
                if abs(x2 - ast_x) <= 2 and abs(y2 - ast_y) <= 2:
                    continue

                xi2 = x2 + offset
                yi2 = y2 + offset

                if t2 < dist[xi2][yi2][ivx2][ivy2]:
                    dist[xi2][yi2][ivx2][ivy2] = t2
                    parent[xi2][yi2][ivx2][ivy2] = (xi, yi, ivx, ivy)
                    heapq.heappush(heap, (t2, xi2, yi2, ivx2, ivy2))

    if goal_state is None:
        raise AssertionError(
            f"No valid path found for target=({target_x},{target_y}) within time {time_limit}"
        )

    # Reconstruct path of states
    path_states = []
    cur = goal_state
    while cur is not None:
        path_states.append(cur)
        xi, yi, ivx, ivy = cur
        cur = parent[xi][yi][ivx][ivy]
    path_states.reverse()

    # Extract sequences of paces for X and Y from states
    x_seq = [PACELIST[state[2]] for state in path_states]
    y_seq = [PACELIST[state[3]] for state in path_states]

    # Strict validation against our own rules
    simulate_and_check(x_seq, y_seq, target_x, target_y, ast_x, ast_y, time_limit)

    return x_seq, y_seq


# ----- Main I/O -----

def main():
    data = sys.stdin.read().strip().splitlines()
    if not data:
        return

    n = int(data[0].strip())
    out_lines = []

    line_idx = 1
    for case_idx in range(1, n + 1):
        # First line: target + time, e.g. "6,0 118"
        target_part, time_part = data[line_idx].strip().split()
        line_idx += 1
        tx_str, ty_str = target_part.split(',')
        target_x = int(tx_str)
        target_y = int(ty_str)
        time_limit = int(time_part)

        # Second line: asteroid position, e.g. "3,0"
        ast_part = data[line_idx].strip()
        line_idx += 1
        ax_str, ay_str = ast_part.split(',')
        ast_x = int(ax_str)
        ast_y = int(ay_str)

        x_seq, y_seq = solve_case(target_x, target_y, ast_x, ast_y, time_limit)

        out_lines.append(" ".join(str(p) for p in x_seq))
        out_lines.append(" ".join(str(p) for p in y_seq))

        # Progress notification to stderr for each completed station path
        sys.stderr.write(
            f"Completed path {case_idx}/{n} to station ({target_x},{target_y}) "
            f"with asteroid at ({ast_x},{ast_y}).\n"
        )
        sys.stderr.flush()

    sys.stdout.write("\n".join(out_lines))


if __name__ == "__main__":
    main()
#
# import sys
# import heapq
#
# # ----- Global pace model (same as before) -----
#
# PACELIST = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
# P_TO_IDX = {p: i for i, p in enumerate(PACELIST)}
#
# # Adjacency of paces: each change is at most one "step" in this graph
# ADJ = {p: [p] for p in PACELIST}
#
#
# def _add_edge(a, b):
#     if b not in ADJ[a]:
#         ADJ[a].append(b)
#     if a not in ADJ[b]:
#         ADJ[b].append(a)
#
#
# # From the earlier levels:
# # -1 ⇆ -2 ⇆ -3 ⇆ -4 ⇆ -5 ⇆ 0 ⇄ 5 ⇄ 4 ⇄ 3 ⇄ 2 ⇄ 1
# _add_edge(0, 5)
# _add_edge(0, -5)
# _add_edge(5, 4)
# _add_edge(4, 3)
# _add_edge(3, 2)
# _add_edge(2, 1)
# _add_edge(-5, -4)
# _add_edge(-4, -3)
# _add_edge(-3, -2)
# _add_edge(-2, -1)
#
#
# # ----- Validation / simulation for full 2D path -----
#
# def simulate_and_check(x_seq, y_seq, target_x, target_y, ast_x, ast_y, time_limit):
#     """
#     Strictly validate the joint 2D sequence of paces:
#
#       - same length, non-empty
#       - all paces legal
#       - first and last pace 0 on both axes
#       - per-axis accel/decel obeys ADJ
#       - time evolution matches the rule used in the solver:
#           * dt_x = 1 if vx == 0 else abs(vx)
#           * dt_y = 1 if vy == 0 else abs(vy)
#           * dt   = max(dt_x, dt_y)
#         and never exceeds time_limit
#       - position starts at (0,0) and ends at (target_x, target_y)
#       - at every step, position is outside the asteroid safety square:
#           max(|x-ast_x|, |y-ast_y|) >= 3
#         (i.e. NOT (|x-ast_x| <= 2 and |y-ast_y| <= 2))
#     """
#
#     assert x_seq and y_seq, "Sequences must be non-empty"
#     assert len(x_seq) == len(y_seq), "X and Y sequences must have equal length"
#
#     # First and last pace must be 0 on each axis
#     assert x_seq[0] == 0 and y_seq[0] == 0, \
#         f"First paces must be 0, got ({x_seq[0]}, {y_seq[0]})"
#     assert x_seq[-1] == 0 and y_seq[-1] == 0, \
#         f"Last paces must be 0, got ({x_seq[-1]}, {y_seq[-1]})"
#
#     x = 0
#     y = 0
#     t = 0
#
#     # initial position must be safe
#     assert not (abs(x - ast_x) <= 2 and abs(y - ast_y) <= 2), \
#         "Initial position inside asteroid safety area"
#
#     prev_vx = None
#     prev_vy = None
#
#     for vx, vy in zip(x_seq, y_seq):
#         # Legal paces
#         assert vx in P_TO_IDX, f"Illegal X pace: {vx}"
#         assert vy in P_TO_IDX, f"Illegal Y pace: {vy}"
#
#         # Accel/decel constraints
#         if prev_vx is not None:
#             assert vx in ADJ[prev_vx], f"Invalid X accel/decel: {prev_vx} -> {vx}"
#         if prev_vy is not None:
#             assert vy in ADJ[prev_vy], f"Invalid Y accel/decel: {prev_vy} -> {vy}"
#
#         # Time increment
#         dt_x = 1 if vx == 0 else abs(vx)
#         dt_y = 1 if vy == 0 else abs(vy)
#         dt = max(dt_x, dt_y)
#         t += dt
#
#         # Position update (one grid step per axis according to sign)
#         dx = 0 if vx == 0 else (1 if vx > 0 else -1)
#         dy = 0 if vy == 0 else (1 if vy > 0 else -1)
#         x += dx
#         y += dy
#
#         # Time limit
#         assert t <= time_limit, f"Time limit exceeded: t={t}, limit={time_limit}"
#
#         # Collision check: asteroid must stay outside safety square of radius 2
#         # => we must reject positions with |x-ast_x| <= 2 AND |y-ast_y| <= 2
#         assert not (abs(x - ast_x) <= 2 and abs(y - ast_y) <= 2), \
#             f"Collision with asteroid at position ({x}, {y})"
#
#         prev_vx, prev_vy = vx, vy
#
#     # Final position
#     assert x == target_x and y == target_y, \
#         f"Final position ({x}, {y}) != target ({target_x}, {target_y})"
#
#
# # ----- Single-case solver using Dijkstra in (x,y,vx,vy) state space -----
#
# def solve_case(target_x, target_y, ast_x, ast_y, time_limit):
#     # Bound the search region generously around start, target, and asteroid
#     margin = 5
#     M = max(abs(target_x), abs(target_y), abs(ast_x), abs(ast_y)) + margin
#     size = 2 * M + 1
#     offset = M
#
#     INF = 10 ** 18
#     V = len(PACELIST)
#
#     # dist[xi][yi][ivx][ivy] = minimal time to reach that state
#     dist = [[[[INF for _ in range(V)] for _ in range(V)]
#              for _ in range(size)] for _ in range(size)]
#     parent = [[[[None for _ in range(V)] for _ in range(V)]
#                for _ in range(size)] for _ in range(size)]
#
#     # Start at (0,0) with v=(0,0). As in previous levels, we first apply pace 0
#     # once (wait 1 time unit, no movement).
#     start_xi = 0 + offset
#     start_yi = 0 + offset
#     iv0 = P_TO_IDX[0]
#
#     # Verify initial position is safe
#     if abs(0 - ast_x) <= 2 and abs(0 - ast_y) <= 2:
#         raise AssertionError("Start position is inside asteroid safety area")
#
#     initial_time = 1
#     if initial_time > time_limit:
#         raise AssertionError("Time limit too small even for initial waiting step")
#
#     dist[start_xi][start_yi][iv0][iv0] = initial_time
#     parent[start_xi][start_yi][iv0][iv0] = None
#     heap = [(initial_time, start_xi, start_yi, iv0, iv0)]
#
#     goal_state = None
#
#     while heap:
#         t, xi, yi, ivx, ivy = heapq.heappop(heap)
#         if t != dist[xi][yi][ivx][ivy]:
#             continue
#         if t > time_limit:
#             continue
#
#         x = xi - offset
#         y = yi - offset
#         vx = PACELIST[ivx]
#         vy = PACELIST[ivy]
#
#         # Check goal: at station with zero velocity on both axes
#         if x == target_x and y == target_y and vx == 0 and vy == 0:
#             goal_state = (xi, yi, ivx, ivy)
#             break
#
#         # Explore neighbors: choose next paces vx', vy'
#         for nvx in ADJ[vx]:
#             ivx2 = P_TO_IDX[nvx]
#             dt_x = 1 if nvx == 0 else abs(nvx)
#             dx = 0 if nvx == 0 else (1 if nvx > 0 else -1)
#
#             for nvy in ADJ[vy]:
#                 ivy2 = P_TO_IDX[nvy]
#                 dt_y = 1 if nvy == 0 else abs(nvy)
#                 dy = 0 if nvy == 0 else (1 if nvy > 0 else -1)
#
#                 dt = max(dt_x, dt_y)
#                 t2 = t + dt
#                 if t2 > time_limit:
#                     continue
#
#                 x2 = x + dx
#                 y2 = y + dy
#
#                 # Stay within bounding box
#                 if not (-M <= x2 <= M and -M <= y2 <= M):
#                     continue
#
#                 # Collision check
#                 if abs(x2 - ast_x) <= 2 and abs(y2 - ast_y) <= 2:
#                     continue
#
#                 xi2 = x2 + offset
#                 yi2 = y2 + offset
#
#                 if t2 < dist[xi2][yi2][ivx2][ivy2]:
#                     dist[xi2][yi2][ivx2][ivy2] = t2
#                     parent[xi2][yi2][ivx2][ivy2] = (xi, yi, ivx, ivy)
#                     heapq.heappush(heap, (t2, xi2, yi2, ivx2, ivy2))
#
#     if goal_state is None:
#         raise AssertionError(
#             f"No valid path found for target=({target_x},{target_y}) within time {time_limit}"
#         )
#
#     # Reconstruct path of states
#     path_states = []
#     cur = goal_state
#     while cur is not None:
#         path_states.append(cur)
#         xi, yi, ivx, ivy = cur
#         cur = parent[xi][yi][ivx][ivy]
#     path_states.reverse()
#
#     # Extract sequences of paces for X and Y from states
#     x_seq = [PACELIST[state[2]] for state in path_states]
#     y_seq = [PACELIST[state[3]] for state in path_states]
#
#     # Strict validation against our own rules
#     simulate_and_check(x_seq, y_seq, target_x, target_y, ast_x, ast_y, time_limit)
#
#     return x_seq, y_seq
#
#
# # ----- Main I/O -----
#
# def main():
#     data = sys.stdin.read().strip().splitlines()
#     if not data:
#         return
#
#     n = int(data[0].strip())
#     out_lines = []
#
#     line_idx = 1
#     for _ in range(n):
#         # First line: target + time, e.g. "6,0 118"
#         target_part, time_part = data[line_idx].strip().split()
#         line_idx += 1
#         tx_str, ty_str = target_part.split(',')
#         target_x = int(tx_str)
#         target_y = int(ty_str)
#         time_limit = int(time_part)
#
#         # Second line: asteroid position, e.g. "3,0"
#         ast_part = data[line_idx].strip()
#         line_idx += 1
#         ax_str, ay_str = ast_part.split(',')
#         ast_x = int(ax_str)
#         ast_y = int(ay_str)
#
#         x_seq, y_seq = solve_case(target_x, target_y, ast_x, ast_y, time_limit)
#
#         out_lines.append(" ".join(str(p) for p in x_seq))
#         out_lines.append(" ".join(str(p) for p in y_seq))
#         # Optional blank line between cases (comment out if not wanted)
#         # out_lines.append("")
#
#     sys.stdout.write("\n".join(out_lines))
#
#
# if __name__ == "__main__":
#     main()
