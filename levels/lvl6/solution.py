import sys
import heapq
import multiprocessing as mp

# ----- Pace model -----

PACELIST = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
P_TO_IDX = {p: i for i, p in enumerate(PACELIST)}

# adjacency per axis: 1 accel/decel step
ADJ = {p: [p] for p in PACELIST}


def _add_edge(a, b):
    if b not in ADJ[a]:
        ADJ[a].append(b)
    if a not in ADJ[b]:
        ADJ[b].append(a)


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


# ----- Helpers -----

def sign(v: int) -> int:
    return (v > 0) - (v < 0)


def pace_duration(p: int) -> int:
    """How many ticks this pace lasts before moving/finishing."""
    return 1 if p == 0 else abs(p)


def build_forbidden_cells(asteroids):
    """
    Given asteroid centers (ax, ay), return a set of forbidden positions (x, y)
    representing a 5x5 block around each asteroid (Chebyshev radius 2).
    """
    forbidden = set()
    for ax, ay in asteroids:
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                forbidden.add((ax + dx, ay + dy))
    return forbidden


def heuristic(x, y, target_x, target_y):
    """
    Admissible heuristic: Chebyshev distance to target (min number of ticks),
    which is also a lower bound on remaining time (each tick costs 1).
    """
    return max(abs(target_x - x), abs(target_y - y))


# ----- Heavy validator for 2D path (micro-tick semantics) -----

def validate_solution(x_seq, y_seq, target_x, target_y, asteroids, time_limit):
    """
    Heavy solution validator under the correct micro-tick timing:

    Per axis:
      - We keep a current pace p and remaining time r.
      - Initially we start with the first pace from the sequence.
      - Each tick:
          r -= 1
          if r == 0:
              if p != 0: move by sign(p)
              choose the next pace (from sequence or implicit 0)
              check adjacency
              set r = duration(new_p)

    Global:
      - x,y start at (0,0)
      - collision against 5x5 around asteroids
      - must reach (target_x,target_y) with both paces = 0
        within time_limit ticks.
    Returns (ok, problems).
    """

    problems = []

    # Basic structural checks
    if not x_seq:
        problems.append("X sequence must be non-empty.")
        return False, problems
    if not y_seq:
        problems.append("Y sequence must be non-empty.")
        return False, problems

    # First pace should be 0 on both axes (as in previous levels)
    if x_seq[0] != 0:
        problems.append(f"First X pace must be 0, got {x_seq[0]}.")
    if y_seq[0] != 0:
        problems.append(f"First Y pace must be 0, got {y_seq[0]}.")

    # All paces must be legal
    for i, p in enumerate(x_seq):
        if p not in P_TO_IDX:
            problems.append(f"X sequence: illegal pace {p} at index {i}.")
    for i, p in enumerate(y_seq):
        if p not in P_TO_IDX:
            problems.append(f"Y sequence: illegal pace {p} at index {i}.")

    forbidden = build_forbidden_cells(asteroids)

    # Initial state at t = 0
    x = 0
    y = 0
    t = 0

    if (x, y) in forbidden:
        problems.append("Start position (0,0) is inside an asteroid 5x5 block.")

    # Axis X
    idx_x = 1  # next pace to consume from x_seq
    px = x_seq[0]
    rx = pace_duration(px)

    # Axis Y
    idx_y = 1
    py = y_seq[0]
    ry = pace_duration(py)

    # Simulation loop: run until we either succeed or exhaust time
    # We treat success as: at a tick boundary we have reached target and paces are 0
    # and there are no remaining non-zero paces to start.
    def success_condition():
        if x != target_x or y != target_y:
            return False
        if px != 0 or py != 0:
            return False
        # If there are remaining paces, ensure they are all 0 (otherwise we'd move later)
        if any(p != 0 for p in x_seq[idx_x:]):
            return False
        if any(p != 0 for p in y_seq[idx_y:]):
            return False
        return True

    # Check at t=0
    if success_condition():
        if t > time_limit:
            problems.append(
                f"Reached target but time {t} exceeds limit {time_limit}."
            )
        ok = len(problems) == 0
        return ok, problems

    while t < time_limit:
        t += 1

        # Tick: decrement timers
        rx -= 1
        ry -= 1

        # Apply moves when timers hit 0
        if rx == 0:
            if px != 0:
                x += sign(px)
            # choose next X pace
            if idx_x < len(x_seq):
                new_px = x_seq[idx_x]
                idx_x += 1
            else:
                new_px = 0  # implicit infinite trailing zeros
            # adjacency check
            if new_px not in ADJ.get(px, []):
                problems.append(
                    f"X accel/decel invalid: {px} -> {new_px} at time {t}."
                )
            px = new_px
            rx = pace_duration(px)

        if ry == 0:
            if py != 0:
                y += sign(py)
            # choose next Y pace
            if idx_y < len(y_seq):
                new_py = y_seq[idx_y]
                idx_y += 1
            else:
                new_py = 0
            if new_py not in ADJ.get(py, []):
                problems.append(
                    f"Y accel/decel invalid: {py} -> {new_py} at time {t}."
                )
            py = new_py
            ry = pace_duration(py)

        # Collision check after moves
        if (x, y) in forbidden:
            problems.append(
                f"Collision at time {t} at position ({x},{y}) inside asteroid 5x5 block."
            )

        # Success?
        if success_condition():
            break

    # After loop, if we never hit success, that's a problem
    if not success_condition():
        problems.append(
            f"Did not reach target ({target_x},{target_y}) with both paces 0 within time {time_limit}."
        )

    ok = (len(problems) == 0)
    return ok, problems


# ----- A* solver on (x, y, px, rx, py, ry) with micro-ticks -----

def solve_case(target_x, target_y, asteroids, time_limit):
    """
    A* search in state space (x, y, px, rx, py, ry).

    Semantics at each micro-tick:
      - We have current paces px,py and remaining times rx,ry (>0).
      - One tick:
          rx -= 1, ry -= 1
          if rx == 0:
              if px != 0: x += sign(px)
              choose new px' in ADJ[px], set rx = duration(px')
          if ry == 0:
              if py != 0: y += sign(py)
              choose new py' in ADJ[py], set ry = duration(py')

    Start:
      - At t=0, at (0,0) with px=0, rx=1, py=0, ry=1 (i.e. initial '0' pace).
    Goal:
      - At some t <= time_limit:
          x == target_x, y == target_y, px == 0, py == 0.
    """

    forbidden = build_forbidden_cells(asteroids)

    # Start must not be inside asteroid block
    if (0, 0) in forbidden:
        raise RuntimeError("Start position is inside an asteroid block.")

    # Bound positions: in t ticks, you can move at most t cells in each axis
    max_coord = time_limit

    # State: (x, y, px, rx, py, ry)
    start_state = (0, 0, 0, 1, 0, 1)
    INF = 10 ** 18

    # g_cost: minimal known time to reach each state
    g_cost = {start_state: 0}
    parent = {start_state: None}

    # Priority queue items: (f, g, x, y, px, rx, py, ry)
    h0 = heuristic(0, 0, target_x, target_y)
    heap = [(h0, 0, 0, 0, 0, 1, 0, 1)]

    goal_state = None

    while heap:
        f, g, x, y, px, rx, py, ry = heapq.heappop(heap)
        state = (x, y, px, rx, py, ry)

        # Skip outdated entries
        if g != g_cost.get(state, INF):
            continue

        # Goal check first (we allow early completion)
        if x == target_x and y == target_y and px == 0 and py == 0:
            goal_state = state
            break

        if g >= time_limit:
            continue

        # Simulate one micro-tick for all possible pace choices
        # First, decrement remaining times
        rx1 = rx - 1
        ry1 = ry - 1

        # Base movement from finishing current paces (movement happens BEFORE new pace choice)
        new_x = x
        new_y = y

        if rx1 == 0 and px != 0:
            new_x += sign(px)
        if ry1 == 0 and py != 0:
            new_y += sign(py)

        # Enforce bounding box
        if abs(new_x) > max_coord or abs(new_y) > max_coord:
            # Even before choosing new paces, we already left the allowed region
            continue

        # Collision check
        if (new_x, new_y) in forbidden:
            continue

        # Now we branch on new paces for axes whose r just hit 0
        # For an axis where r1 > 0, the pace stays the same and r becomes r1.

        # Possible next (px2, rx2)
        next_x_options = []
        if rx1 > 0:
            next_x_options.append((px, rx1))
        else:
            # finished X pace: choose new px2 in ADJ[px]
            for px2 in ADJ[px]:
                rx2 = pace_duration(px2)
                next_x_options.append((px2, rx2))

        # Possible next (py2, ry2)
        next_y_options = []
        if ry1 > 0:
            next_y_options.append((py, ry1))
        else:
            for py2 in ADJ[py]:
                ry2 = pace_duration(py2)
                next_y_options.append((py2, ry2))

        # Combine options
        for px2, rx2 in next_x_options:
            for py2, ry2 in next_y_options:
                g2 = g + 1
                if g2 > time_limit:
                    continue

                state2 = (new_x, new_y, px2, rx2, py2, ry2)
                prev_best = g_cost.get(state2, INF)
                if g2 < prev_best:
                    g_cost[state2] = g2
                    parent[state2] = state
                    h2 = heuristic(new_x, new_y, target_x, target_y)
                    f2 = g2 + h2
                    heapq.heappush(heap, (f2, g2, new_x, new_y, px2, rx2, py2, ry2))

    if goal_state is None:
        raise RuntimeError(
            f"No path found to target=({target_x},{target_y}) within time {time_limit} "
            f"(asteroid at {asteroids[0][0]}, {asteroids[0][1]})"
        )

    # Reconstruct path of states from start to goal
    path_states = []
    cur = goal_state
    while cur is not None:
        path_states.append(cur)
        cur = parent[cur]
    path_states.reverse()  # from start to goal

    # ----- Reconstruct pace sequences from state path -----
    # State is (x, y, px, rx, py, ry) at tick boundaries.
    # We start at t=0 with state0 and know that px0, py0 are the first paces.
    x_seq = []
    y_seq = []

    if not path_states:
        raise RuntimeError("Internal error: empty path_states.")

    # Initial paces
    x_seq.append(path_states[0][2])  # px0
    y_seq.append(path_states[0][4])  # py0

    # For each tick transition, if the previous rx or ry was 1,
    # that means the pace finished during that tick and a new pace started.
    for i in range(1, len(path_states)):
        x_prev, y_prev, px_prev, rx_prev, py_prev, ry_prev = path_states[i - 1]
        x_cur, y_cur, px_cur, rx_cur, py_cur, ry_cur = path_states[i]

        # X axis: if rx_prev == 1, then during this tick we finished px_prev and started px_cur
        if rx_prev == 1:
            x_seq.append(px_cur)

        # Y axis similarly
        if ry_prev == 1:
            y_seq.append(py_cur)

    # Heavy validation under correct semantics
    ok, problems = validate_solution(
        x_seq, y_seq, target_x, target_y, asteroids, time_limit
    )
    if not ok:
        sys.stderr.write(
            "[WARNING] Invalid solution detected by validator "
            f"for target=({target_x},{target_y}) with asteroid at {asteroids[0]}:\n"
        )
        for msg in problems:
            sys.stderr.write("  - " + msg + "\n")
        sys.stderr.flush()

    return x_seq, y_seq


# ----- Parallel wrapper & Main I/O for the given format -----

def _solve_case_wrapper(args):
    """
    Wrapper so we can use Pool.starmap easily.
    args = (target_x, target_y, asteroid, time_limit, case_idx)
    """
    target_x, target_y, asteroid, time_limit, case_idx = args
    x_seq, y_seq = solve_case(target_x, target_y, [asteroid], time_limit)
    return case_idx, target_x, target_y, asteroid, x_seq, y_seq


def main():
    # with open("input.txt") as f:
    #     fjdkfdjk = f.read()
    # data = fjdkfdjk.strip().splitlines()
    data = sys.stdin.read().strip().splitlines()
    if not data:
        return

    # Format:
    # N
    # tx,ty T
    # ax,ay
    # (repeated N times)
    line_idx = 0
    n = int(data[line_idx].strip())
    line_idx += 1

    cases = []

    for case_idx in range(1, n + 1):
        # Target + time: "6,0 58"
        target_part, time_part = data[line_idx].strip().split()
        line_idx += 1
        tx_str, ty_str = target_part.split(',')
        target_x = int(tx_str)
        target_y = int(ty_str)
        time_limit = int(time_part)

        # Single asteroid: "3,0"
        ax_str, ay_str = data[line_idx].strip().split(',')
        line_idx += 1
        asteroid = (int(ax_str), int(ay_str))

        cases.append((target_x, target_y, asteroid, time_limit, case_idx))

    # Determine number of worker processes: use 3/4 of available cores (at least 1)
    cpu_count = mp.cpu_count() or 1
    workers = max(1, max(1, (cpu_count * 3) // 4))

    # Run in parallel; results are returned in completion order, but we sort
    # by case_idx to preserve input ordering when printing.
    with mp.Pool(processes=workers) as pool:
        results = pool.map(_solve_case_wrapper, cases)

    # Sort by case index to ensure deterministic ordering of output
    results.sort(key=lambda r: r[0])

    out_lines = []

    for case_idx, target_x, target_y, asteroid, x_seq, y_seq in results:
        out_lines.append(" ".join(str(p) for p in x_seq))
        out_lines.append(" ".join(str(p) for p in y_seq))

        sys.stderr.write(
            f"[A*] Completed case {case_idx}/{n} to ({target_x},{target_y}) "
            f"with asteroid at {asteroid}.\n"
        )
        sys.stderr.flush()

    # with open("output.txt", 'w') as f:
    #     f.write("\n".join(out_lines))
    sys.stdout.write("\n".join(out_lines))


if __name__ == "__main__":
    main()



# import sys
# import heapq
#
# # ----- Pace model -----
#
# PACELIST = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
# P_TO_IDX = {p: i for i, p in enumerate(PACELIST)}
#
# # adjacency per axis: 1 accel/decel step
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
# # ----- Helpers -----
#
# def sign(v: int) -> int:
#     return (v > 0) - (v < 0)
#
#
# def pace_duration(p: int) -> int:
#     """How many ticks this pace lasts before moving/finishing."""
#     return 1 if p == 0 else abs(p)
#
#
# def build_forbidden_cells(asteroids):
#     """
#     Given asteroid centers (ax, ay), return a set of forbidden positions (x, y)
#     representing a 5x5 block around each asteroid (Chebyshev radius 2).
#     """
#     forbidden = set()
#     for ax, ay in asteroids:
#         for dx in range(-2, 3):
#             for dy in range(-2, 3):
#                 forbidden.add((ax + dx, ay + dy))
#     return forbidden
#
#
# def heuristic(x, y, target_x, target_y):
#     """
#     Admissible heuristic: Chebyshev distance to target (min number of ticks),
#     which is also a lower bound on remaining time (each tick costs 1).
#     """
#     return max(abs(target_x - x), abs(target_y - y))
#
#
# # ----- Heavy validator for 2D path (micro-tick semantics) -----
#
# def validate_solution(x_seq, y_seq, target_x, target_y, asteroids, time_limit):
#     """
#     Heavy solution validator under the correct micro-tick timing:
#
#     Per axis:
#       - We keep a current pace p and remaining time r.
#       - Initially we start with the first pace from the sequence.
#       - Each tick:
#           r -= 1
#           if r == 0:
#               if p != 0: move by sign(p)
#               choose the next pace (from sequence or implicit 0)
#               check adjacency
#               set r = duration(new_p)
#
#     Global:
#       - x,y start at (0,0)
#       - collision against 5x5 around asteroids
#       - must reach (target_x,target_y) with both paces = 0
#         within time_limit ticks.
#     Returns (ok, problems).
#     """
#
#     problems = []
#
#     # Basic structural checks
#     if not x_seq:
#         problems.append("X sequence must be non-empty.")
#         return False, problems
#     if not y_seq:
#         problems.append("Y sequence must be non-empty.")
#         return False, problems
#
#     # First pace should be 0 on both axes (as in previous levels)
#     if x_seq[0] != 0:
#         problems.append(f"First X pace must be 0, got {x_seq[0]}.")
#     if y_seq[0] != 0:
#         problems.append(f"First Y pace must be 0, got {y_seq[0]}.")
#
#     # All paces must be legal
#     for i, p in enumerate(x_seq):
#         if p not in P_TO_IDX:
#             problems.append(f"X sequence: illegal pace {p} at index {i}.")
#     for i, p in enumerate(y_seq):
#         if p not in P_TO_IDX:
#             problems.append(f"Y sequence: illegal pace {p} at index {i}.")
#
#     forbidden = build_forbidden_cells(asteroids)
#
#     # Initial state at t = 0
#     x = 0
#     y = 0
#     t = 0
#
#     if (x, y) in forbidden:
#         problems.append("Start position (0,0) is inside an asteroid 5x5 block.")
#
#     # Axis X
#     idx_x = 1  # next pace to consume from x_seq
#     px = x_seq[0]
#     rx = pace_duration(px)
#
#     # Axis Y
#     idx_y = 1
#     py = y_seq[0]
#     ry = pace_duration(py)
#
#     # Simulation loop: run until we either succeed or exhaust time
#     # We treat success as: at a tick boundary we have reached target and paces are 0
#     # and there are no remaining non-zero paces to start.
#     def success_condition():
#         if x != target_x or y != target_y:
#             return False
#         if px != 0 or py != 0:
#             return False
#         # If there are remaining paces, ensure they are all 0 (otherwise we'd move later)
#         if any(p != 0 for p in x_seq[idx_x:]):
#             return False
#         if any(p != 0 for p in y_seq[idx_y:]):
#             return False
#         return True
#
#     # Check at t=0
#     if success_condition():
#         if t > time_limit:
#             problems.append(
#                 f"Reached target but time {t} exceeds limit {time_limit}."
#             )
#         ok = len(problems) == 0
#         return ok, problems
#
#     while t < time_limit:
#         t += 1
#
#         # Tick: decrement timers
#         rx -= 1
#         ry -= 1
#
#         # Apply moves when timers hit 0
#         if rx == 0:
#             if px != 0:
#                 x += sign(px)
#             # choose next X pace
#             if idx_x < len(x_seq):
#                 new_px = x_seq[idx_x]
#                 idx_x += 1
#             else:
#                 new_px = 0  # implicit infinite trailing zeros
#             # adjacency check
#             if new_px not in ADJ.get(px, []):
#                 problems.append(
#                     f"X accel/decel invalid: {px} -> {new_px} at time {t}."
#                 )
#             px = new_px
#             rx = pace_duration(px)
#
#         if ry == 0:
#             if py != 0:
#                 y += sign(py)
#             # choose next Y pace
#             if idx_y < len(y_seq):
#                 new_py = y_seq[idx_y]
#                 idx_y += 1
#             else:
#                 new_py = 0
#             if new_py not in ADJ.get(py, []):
#                 problems.append(
#                     f"Y accel/decel invalid: {py} -> {new_py} at time {t}."
#                 )
#             py = new_py
#             ry = pace_duration(py)
#
#         # Collision check after moves
#         if (x, y) in forbidden:
#             problems.append(
#                 f"Collision at time {t} at position ({x},{y}) inside asteroid 5x5 block."
#             )
#
#         # Success?
#         if success_condition():
#             break
#
#     # After loop, if we never hit success, that's a problem
#     if not success_condition():
#         problems.append(
#             f"Did not reach target ({target_x},{target_y}) with both paces 0 within time {time_limit}."
#         )
#
#     ok = (len(problems) == 0)
#     return ok, problems
#
#
# # ----- A* solver on (x, y, px, rx, py, ry) with micro-ticks -----
#
# def solve_case(target_x, target_y, asteroids, time_limit):
#     """
#     A* search in state space (x, y, px, rx, py, ry).
#
#     Semantics at each micro-tick:
#       - We have current paces px,py and remaining times rx,ry (>0).
#       - One tick:
#           rx -= 1, ry -= 1
#           if rx == 0:
#               if px != 0: x += sign(px)
#               choose new px' in ADJ[px], set rx = duration(px')
#           if ry == 0:
#               if py != 0: y += sign(py)
#               choose new py' in ADJ[py], set ry = duration(py')
#
#     Start:
#       - At t=0, at (0,0) with px=0, rx=1, py=0, ry=1 (i.e. initial '0' pace).
#     Goal:
#       - At some t <= time_limit:
#           x == target_x, y == target_y, px == 0, py == 0.
#     """
#
#     forbidden = build_forbidden_cells(asteroids)
#
#     # Start must not be inside asteroid block
#     if (0, 0) in forbidden:
#         raise RuntimeError("Start position is inside an asteroid block.")
#
#     # Bound positions: in t ticks, you can move at most t cells in each axis
#     max_coord = time_limit
#
#     # State: (x, y, px, rx, py, ry)
#     start_state = (0, 0, 0, 1, 0, 1)
#     INF = 10 ** 18
#
#     # g_cost: minimal known time to reach each state
#     g_cost = {start_state: 0}
#     parent = {start_state: None}
#
#     # Priority queue items: (f, g, x, y, px, rx, py, ry)
#     h0 = heuristic(0, 0, target_x, target_y)
#     heap = [(h0, 0, 0, 0, 0, 1, 0, 1)]
#
#     goal_state = None
#
#     while heap:
#         f, g, x, y, px, rx, py, ry = heapq.heappop(heap)
#         state = (x, y, px, rx, py, ry)
#
#         # Skip outdated entries
#         if g != g_cost.get(state, INF):
#             continue
#
#         # Goal check first (we allow early completion)
#         if x == target_x and y == target_y and px == 0 and py == 0:
#             goal_state = state
#             break
#
#         if g >= time_limit:
#             continue
#
#         # Simulate one micro-tick for all possible pace choices
#         # First, decrement remaining times
#         rx1 = rx - 1
#         ry1 = ry - 1
#
#         # Base movement from finishing current paces (movement happens BEFORE new pace choice)
#         new_x = x
#         new_y = y
#
#         if rx1 == 0 and px != 0:
#             new_x += sign(px)
#         if ry1 == 0 and py != 0:
#             new_y += sign(py)
#
#         # Enforce bounding box
#         if abs(new_x) > max_coord or abs(new_y) > max_coord:
#             # Even before choosing new paces, we already left the allowed region
#             continue
#
#         # Collision check
#         if (new_x, new_y) in forbidden:
#             continue
#
#         # Now we branch on new paces for axes whose r just hit 0
#         # For an axis where r1 > 0, the pace stays the same and r becomes r1.
#
#         # Possible next (px2, rx2)
#         next_x_options = []
#         if rx1 > 0:
#             next_x_options.append((px, rx1))
#         else:
#             # finished X pace: choose new px2 in ADJ[px]
#             for px2 in ADJ[px]:
#                 rx2 = pace_duration(px2)
#                 next_x_options.append((px2, rx2))
#
#         # Possible next (py2, ry2)
#         next_y_options = []
#         if ry1 > 0:
#             next_y_options.append((py, ry1))
#         else:
#             for py2 in ADJ[py]:
#                 ry2 = pace_duration(py2)
#                 next_y_options.append((py2, ry2))
#
#         # Combine options
#         for px2, rx2 in next_x_options:
#             for py2, ry2 in next_y_options:
#                 g2 = g + 1
#                 if g2 > time_limit:
#                     continue
#
#                 state2 = (new_x, new_y, px2, rx2, py2, ry2)
#                 prev_best = g_cost.get(state2, INF)
#                 if g2 < prev_best:
#                     g_cost[state2] = g2
#                     parent[state2] = state
#                     h2 = heuristic(new_x, new_y, target_x, target_y)
#                     f2 = g2 + h2
#                     heapq.heappush(heap, (f2, g2, new_x, new_y, px2, rx2, py2, ry2))
#
#     if goal_state is None:
#         raise RuntimeError(
#             f"No path found to target=({target_x},{target_y}) within time {time_limit} "
#             f"(asteroid at {asteroids[0][0]}, {asteroids[0][1]})"
#         )
#
#     # Reconstruct path of states from start to goal
#     path_states = []
#     cur = goal_state
#     while cur is not None:
#         path_states.append(cur)
#         cur = parent[cur]
#     path_states.reverse()  # from start to goal
#
#     # ----- Reconstruct pace sequences from state path -----
#     # State is (x, y, px, rx, py, ry) at tick boundaries.
#     # We start at t=0 with state0 and know that px0, py0 are the first paces.
#     x_seq = []
#     y_seq = []
#
#     if not path_states:
#         raise RuntimeError("Internal error: empty path_states.")
#
#     # Initial paces
#     x_seq.append(path_states[0][2])  # px0
#     y_seq.append(path_states[0][4])  # py0
#
#     # For each tick transition, if the previous rx or ry was 1,
#     # that means the pace finished during that tick and a new pace started.
#     for i in range(1, len(path_states)):
#         x_prev, y_prev, px_prev, rx_prev, py_prev, ry_prev = path_states[i - 1]
#         x_cur, y_cur, px_cur, rx_cur, py_cur, ry_cur = path_states[i]
#
#         # X axis: if rx_prev == 1, then during this tick we finished px_prev and started px_cur
#         if rx_prev == 1:
#             x_seq.append(px_cur)
#
#         # Y axis similarly
#         if ry_prev == 1:
#             y_seq.append(py_cur)
#
#     # Heavy validation under correct semantics
#     ok, problems = validate_solution(
#         x_seq, y_seq, target_x, target_y, asteroids, time_limit
#     )
#     if not ok:
#         sys.stderr.write(
#             "[WARNING] Invalid solution detected by validator "
#             f"for target=({target_x},{target_y}) with asteroid at {asteroids[0]}:\n"
#         )
#         for msg in problems:
#             sys.stderr.write("  - " + msg + "\n")
#         sys.stderr.flush()
#
#     return x_seq, y_seq
#
#
# # ----- Main I/O for the given format -----
#
# def main():
#     data = sys.stdin.read().strip().splitlines()
#     if not data:
#         return
#
#     # Format:
#     # N
#     # tx,ty T
#     # ax,ay
#     # (repeated N times)
#     line_idx = 0
#     n = int(data[line_idx].strip())
#     line_idx += 1
#
#     out_lines = []
#
#     for case_idx in range(1, n + 1):
#         # Target + time: "6,0 58"
#         target_part, time_part = data[line_idx].strip().split()
#         line_idx += 1
#         tx_str, ty_str = target_part.split(',')
#         target_x = int(tx_str)
#         target_y = int(ty_str)
#         time_limit = int(time_part)
#
#         # Single asteroid: "3,0"
#         ax_str, ay_str = data[line_idx].strip().split(',')
#         line_idx += 1
#         asteroid = (int(ax_str), int(ay_str))
#         asteroids = [asteroid]
#
#         x_seq, y_seq = solve_case(target_x, target_y, asteroids, time_limit)
#
#         out_lines.append(" ".join(str(p) for p in x_seq))
#         out_lines.append(" ".join(str(p) for p in y_seq))
#
#         sys.stderr.write(
#             f"[A*] Completed case {case_idx}/{n} to ({target_x},{target_y}) "
#             f"with asteroid at {asteroid}.\n"
#         )
#         sys.stderr.flush()
#
#     sys.stdout.write("\n".join(out_lines))
#
#
# if __name__ == "__main__":
#     main()
