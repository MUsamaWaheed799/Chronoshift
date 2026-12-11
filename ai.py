"""CHRONOSHIFT AI: BFS, A*, DFS, heuristics, hint planner and the per-move search log (single file).

Sections
--------
1. Neighbour generator   (uses the SAME rules as the player: game.validate_move / validate_switch)
2. Algorithms            bfs_search, astar_search, dfs_search
3. Heuristics
4. Hint planner          (which objective is next) + full-mission solvers (used by the tests)
5. Move log              route stack (DFS idea) + analyze_step (what search ran for the last move)

Search state (spec section 10):  (x, y, timeline, past_collected, present_collected, future_collected)

Every action (4 moves + 2 timeline switches) costs exactly 1, therefore:
  * BFS  is optimal (first goal taken from the FIFO queue is the shortest),
  * A*   with an admissible + consistent heuristic is optimal too and explores fewer states,
  * DFS  finds *a* path, not necessarily the shortest one (it goes deep and BACKTRACKS).
"""

import heapq
from collections import deque
from itertools import count
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from game import DIRECTIONS, TIMELINES, GameState, validate_move, validate_switch

State = Tuple[int, int, str, bool, bool, bool]
NeighborFn = Callable[[State], Iterable[Tuple[str, State]]]
SUPPORTED_ALGORITHMS = ("bfs", "astar", "dfs")


# --------------------------------------------------------------------------------------
# 1. NEIGHBOUR GENERATOR (successor function)
# --------------------------------------------------------------------------------------
def get_neighbors(state: State, level: dict, unlocked: Optional[Dict[str, bool]] = None,
                  collectable: Optional[set] = None) -> List[Tuple[str, State]]:
    """All legal next states from `state` as (action, new_state).

    unlocked    : which timelines may be entered (None = all).
    collectable : timelines whose crystal may be picked up right now (None = any).
                  Normal mode only allows the crystal of the current story stage.
    """
    x, y, tl, past, present, future = state
    flags = {"past": past, "present": present, "future": future}

    def with_pickup(nx: int, ny: int, ntl: str) -> State:
        f = dict(flags)
        c = level["crystals"][ntl]
        if (nx, ny) == (c["x"], c["y"]) and (collectable is None or ntl in collectable):
            f[ntl] = True
        return (nx, ny, ntl, f["past"], f["present"], f["future"])

    result: List[Tuple[str, State]] = []
    for direction in DIRECTIONS:                                   # UP, DOWN, LEFT, RIGHT
        ok, nx, ny, _ = validate_move(level, x, y, tl, direction)
        if ok:
            result.append((direction, with_pickup(nx, ny, tl)))
    for target in TIMELINES:                                       # SWITCH_TO_PAST / PRESENT / FUTURE
        if target != tl:
            ok, _ = validate_switch(level, x, y, tl, target, unlocked)
            if ok:
                result.append((f"switch_to_{target}", with_pickup(x, y, target)))
    return result


# --------------------------------------------------------------------------------------
# 2. ALGORITHMS
# --------------------------------------------------------------------------------------
def _route(parent: dict, goal: State) -> Tuple[List[State], List[str]]:
    """Walk the parent pointers back from the goal -> (states, actions) in start-to-goal order."""
    states: List[State] = []
    actions: List[str] = []
    cur: Optional[State] = goal
    while cur is not None:
        prev, action = parent[cur]
        if prev is not None:
            states.append(cur)
            actions.append(action)
        cur = prev
    states.reverse()
    actions.reverse()
    return states, actions


def _result(found: bool, goal: Optional[State], states: List[State], actions: List[str], explored: int) -> dict:
    return {
        "found": found,
        "goal_state": goal,
        "path": [[s[0], s[1], s[2]] for s in states],
        "actions": actions,
        "next_action": actions[0] if actions else None,
        "explored_states": explored,
        "path_cost": len(actions),
    }


def bfs_search(start: State, is_goal: Callable[[State], bool], neighbors: NeighborFn) -> dict:
    """BREADTH-FIRST SEARCH: FIFO queue, nearest states first -> shortest path (all costs equal 1)."""
    queue = deque([start])                       # FIFO queue = the frontier
    parent: Dict[State, Tuple[Optional[State], Optional[str]]] = {start: (None, None)}   # also = "visited"
    explored = 0
    while queue:
        current = queue.popleft()                # oldest (closest) state first
        explored += 1
        if is_goal(current):
            states, actions = _route(parent, current)
            return _result(True, current, states, actions, explored)
        for action, nxt in neighbors(current):
            if nxt not in parent:                # never queue a state twice
                parent[nxt] = (current, action)
                queue.append(nxt)
    return _result(False, None, [], [], explored)


def astar_search(start: State, is_goal: Callable[[State], bool], neighbors: NeighborFn,
                 heuristic: Callable[[State], int]) -> dict:
    """A* SEARCH: always expand the state with the lowest f(n) = g(n) + h(n).

    g(n) = real number of actions from the start,  h(n) = heuristic estimate to the goal.
    With an admissible heuristic (never overestimates) the first goal popped is optimal.
    """
    tie = count()                                # tie-breaker so the heap never compares states
    h0 = heuristic(start)
    heap = [(h0, h0, next(tie), 0, start)]       # (f, h, tie, g, state)
    g_best: Dict[State, int] = {start: 0}
    parent: Dict[State, Tuple[Optional[State], Optional[str]]] = {start: (None, None)}
    explored = 0
    while heap:
        _f, _h, _t, g, current = heapq.heappop(heap)
        if g > g_best[current]:
            continue                             # stale entry: a cheaper way to this state was found later
        explored += 1
        if is_goal(current):
            states, actions = _route(parent, current)
            res = _result(True, current, states, actions, explored)
            res["start_scores"] = {"g": 0, "h": h0, "f": h0}
            res["node_scores"] = [
                {"x": s[0], "y": s[1], "timeline": s[2], "action": a, "g": i + 1,
                 "h": heuristic(s), "f": i + 1 + heuristic(s)}
                for i, (s, a) in enumerate(zip(states, actions))
            ]
            return res
        for action, nxt in neighbors(current):
            ng = g + 1
            if ng < g_best.get(nxt, float("inf")):      # found a cheaper way to nxt
                g_best[nxt] = ng
                parent[nxt] = (current, action)
                h = heuristic(nxt)
                heapq.heappush(heap, (ng + h, h, next(tie), ng, nxt))
    res = _result(False, None, [], [], explored)
    res["start_scores"] = {"g": 0, "h": h0, "f": h0}
    res["node_scores"] = []
    return res


def dfs_search(start: State, is_goal: Callable[[State], bool], neighbors: NeighborFn) -> dict:
    """DEPTH-FIRST SEARCH: go as deep as possible, BACKTRACK when stuck (explicit stack).

    Not optimal - the path it returns can be much longer than the BFS / A* path.
    `backtracks` counts how many times the search had to pop a dead end off the stack.
    """
    if is_goal(start):
        res = _result(True, start, [], [], 1)
        res["backtracks"] = 0
        return res
    visited = {start}
    explored = 1
    backtracks = 0
    # Each stack entry = (state, action that led here, iterator over the state's neighbours).
    stack = [(start, None, iter(neighbors(start)))]
    while stack:
        _state, _action, it = stack[-1]
        step = next(it, None)
        if step is None:                         # no unvisited neighbour left -> dead end -> BACKTRACK
            stack.pop()
            backtracks += 1
            continue
        action, nxt = step
        if nxt in visited:
            continue
        visited.add(nxt)
        explored += 1
        stack.append((nxt, action, iter(neighbors(nxt))))   # go deeper
        if is_goal(nxt):
            states = [s for s, _a, _i in stack[1:]]          # the stack IS the path
            actions = [a for _s, a, _i in stack[1:]]
            res = _result(True, nxt, states, actions, explored)
            res["backtracks"] = backtracks
            return res
    res = _result(False, None, [], [], explored)
    res["backtracks"] = backtracks
    return res


# --------------------------------------------------------------------------------------
# 3. HEURISTICS  (admissible: they never overestimate the real remaining cost)
# --------------------------------------------------------------------------------------
def manhattan_with_switch(x: int, y: int, timeline: str, tx: int, ty: int, ttimeline: str) -> int:
    """h(n) = |x1-x2| + |y1-y2| + (1 if the timeline must change else 0)   (spec section 7.2)."""
    return abs(x - tx) + abs(y - ty) + (0 if timeline == ttimeline else 1)


def single_target_heuristic(state: State, tx: int, ty: int, ttimeline: str) -> int:
    return manhattan_with_switch(state[0], state[1], state[2], tx, ty, ttimeline)


def next_objective_heuristic(state: State, level: dict, start_flags: Tuple[bool, bool, bool]) -> int:
    """Alternative mode hint: distance to the NEAREST still-missing crystal (or the portal)."""
    x, y, tl = state[0], state[1], state[2]
    current = {"past": state[3], "present": state[4], "future": state[5]}
    initial = dict(zip(TIMELINES, start_flags))
    missing = [t for t in TIMELINES if not initial[t]]
    if missing:
        if any(current[t] for t in missing):
            return 0                                          # a goal state
        return min(manhattan_with_switch(x, y, tl, level["crystals"][t]["x"], level["crystals"][t]["y"], t)
                   for t in missing)
    p = level["portal"]
    return manhattan_with_switch(x, y, tl, p["x"], p["y"], p["timeline"])


def full_mission_heuristic(state: State, level: dict) -> int:
    """Lower bound for the whole mission: the FARTHEST missing crystal (or the portal)."""
    x, y, tl = state[0], state[1], state[2]
    flags = dict(zip(TIMELINES, (state[3], state[4], state[5])))
    missing = [t for t in TIMELINES if not flags[t]]
    if missing:
        return max(manhattan_with_switch(x, y, tl, level["crystals"][t]["x"], level["crystals"][t]["y"], t)
                   for t in missing)
    p = level["portal"]
    return manhattan_with_switch(x, y, tl, p["x"], p["y"], p["timeline"])


# --------------------------------------------------------------------------------------
# 4. HINT PLANNER
# --------------------------------------------------------------------------------------
def _run(algo: str, start: State, is_goal, neighbors, heuristic) -> dict:
    if algo == "bfs":
        return bfs_search(start, is_goal, neighbors)
    if algo == "dfs":
        return dfs_search(start, is_goal, neighbors)
    return astar_search(start, is_goal, neighbors, heuristic)


def current_target(state: GameState) -> Optional[Tuple[int, int, str, str, set]]:
    """Normal mode: the objective of the current story stage -> (x, y, timeline, label, collectable)."""
    p, c = state.level_config["portal"], state.level_config["crystals"]
    table = {
        "collect_present_crystal": (c["present"]["x"], c["present"]["y"], "present", "Present Crystal", {"present"}),
        "discover_past_crystal": (c["past"]["x"], c["past"]["y"], "present", "Time Rift (Present grid) - unlocks Past", set()),
        "collect_past_crystal": (c["past"]["x"], c["past"]["y"], "past", "Past Crystal", {"past"}),
        "discover_future_crystal": (c["future"]["x"], c["future"]["y"], "past", "Time Rift (Past grid) - unlocks Future", set()),
        "collect_future_crystal": (c["future"]["x"], c["future"]["y"], "future", "Future Crystal", {"future"}),
        "reach_future_endpoint": (p["x"], p["y"], "future", "Final Endpoint (Future)", set()),
        "return_present_endpoint": (p["x"], p["y"], "present", "Final Portal (Present)", set()),
    }
    return table.get(state.progression_stage)


def plan_hint(state: GameState, algorithm: str) -> dict:
    """Route from the player's current state to the next objective, using BFS, A* or DFS."""
    algo = algorithm.strip().lower()
    if algo not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Choose 'bfs', 'astar' or 'dfs'.")
    level = state.level_config
    start = state.to_search_state()
    unlocked = dict(state.unlocked_timelines)

    if state.exploration_mode == "normal":
        tx, ty, ttl, label, collectable = current_target(state) or (0, 0, "present", "Completed", set())
        is_goal = lambda s: (s[0], s[1], s[2]) == (tx, ty, ttl)
        neighbors = lambda s: get_neighbors(s, level, unlocked, collectable)
        heuristic = lambda s: single_target_heuristic(s, tx, ty, ttl)
    else:   # alternative mode: nearest uncollected crystal, or the portal once all are collected
        flags = (start[3], start[4], start[5])
        p = level["portal"]
        if all(flags):
            is_goal = lambda s: (s[0], s[1], s[2]) == (p["x"], p["y"], p["timeline"])
            label = "Final Portal (Present)"
        else:
            is_goal = lambda s: any(n and not o for n, o in zip(s[3:], flags))
            label = "Next Missing Crystal"
        neighbors = lambda s: get_neighbors(s, level, unlocked, None)
        heuristic = lambda s: next_objective_heuristic(s, level, flags)

    res = _run(algo, start, is_goal, neighbors, heuristic)
    goal = res["goal_state"]
    if state.exploration_mode != "normal" and goal and not all(start[3:]):
        label = {"past": "Past Crystal", "present": "Present Crystal", "future": "Future Crystal"}[
            next(t for t, n, o in zip(TIMELINES, goal[3:], start[3:]) if n and not o)]
    fmt = lambda s: {"x": s[0], "y": s[1], "timeline": s[2],
                     "crystals": {"past": s[3], "present": s[4], "future": s[5]}}
    out = {
        "found": res["found"], "algorithm": algo,
        "start_state": fmt(start), "target_state": fmt(goal) if goal else None,
        "target_label": label, "path": res["path"], "actions": res["actions"],
        "next_action": res["next_action"], "explored_states": res["explored_states"],
        "path_cost": res["path_cost"],
        "message": (f"{algo.upper()} found a {res['path_cost']}-step route to {label} after exploring "
                    f"{res['explored_states']} states." if res["found"]
                    else "No valid path was found from the current state."),
        "astar_details": None, "dfs_details": None,
    }
    if algo == "astar":
        out["astar_details"] = {"start_scores": res["start_scores"], "sample_steps": res["node_scores"][:5]}
    if algo == "dfs":
        out["dfs_details"] = {"backtracks": res["backtracks"],
                              "note": "DFS returns the first path it stumbles on - it is usually longer than the BFS/A* path."}
    return out


def walk_route(state: GameState, tx: int, ty: int) -> Optional[List[str]]:
    """Click-to-move: shortest walking route inside the CURRENT timeline (BFS). None if unreachable."""
    level = state.level_config
    start = state.to_search_state()
    only_moves = lambda s: [(a, n) for a, n in get_neighbors(s, level, {}, set()) if not a.startswith("switch")]
    res = bfs_search(start, lambda s: (s[0], s[1]) == (tx, ty), only_moves)
    return res["actions"] if res["found"] else None


def solve_normal_progression(level: dict, algorithm: str = "astar") -> dict:
    """Solve a whole level in story order (used by the tests to prove every layout is solvable)."""
    algo = algorithm.strip().lower()
    c, p, s = level["crystals"], level["portal"], level["start"]
    only = lambda *t: {k: k in t for k in TIMELINES}
    stages = [   # (unlocked timelines, target x, y, timeline, collectable crystals)
        (only("present"), c["present"]["x"], c["present"]["y"], "present", {"present"}),
        (only("present"), c["past"]["x"], c["past"]["y"], "present", set()),                # walk onto the Past rift
        (only("present", "past"), c["past"]["x"], c["past"]["y"], "past", {"past"}),
        (only("present", "past"), c["future"]["x"], c["future"]["y"], "past", set()),       # walk onto the Future rift
        (only("present", "past", "future"), c["future"]["x"], c["future"]["y"], "future", {"future"}),
        (only("present", "past", "future"), p["x"], p["y"], "future", set()),
        (only("present", "past", "future"), p["x"], p["y"], "present", set()),
    ]
    cur: State = (s["x"], s["y"], s["timeline"], False, False, False)
    total, explored, actions = 0, 0, []
    for unlocked, tx, ty, ttl, collectable in stages:
        res = _run(algo, cur, lambda st: (st[0], st[1], st[2]) == (tx, ty, ttl),
                   lambda st: get_neighbors(st, level, unlocked, collectable),
                   lambda st: single_target_heuristic(st, tx, ty, ttl))
        explored += res["explored_states"]
        if not res["found"]:
            return {"found": False, "path_cost": total, "explored_states": explored, "actions": actions}
        total += res["path_cost"]
        actions += res["actions"]
        cur = res["goal_state"]
    return {"found": True, "path_cost": total, "explored_states": explored, "actions": actions, "goal_state": cur}


def solve_full_mission(level: dict, algorithm: str = "astar") -> dict:
    """Alternative-mode solve: every timeline unlocked, any crystal order, then the portal."""
    s, p = level["start"], level["portal"]
    start: State = (s["x"], s["y"], s["timeline"], False, False, False)
    done = lambda st: st[3] and st[4] and st[5] and (st[0], st[1], st[2]) == (p["x"], p["y"], p["timeline"])
    return _run(algorithm.strip().lower(), start, done, lambda st: get_neighbors(st, level),
                lambda st: full_mission_heuristic(st, level))


# --------------------------------------------------------------------------------------
# 5. MOVE LOG: route stack (DFS idea) + per-move search report
# --------------------------------------------------------------------------------------
def track_route(state: GameState) -> dict:
    """Keep the DFS-style ROUTE STACK of states the player walked through.

    * new state          -> PUSH   (forward exploration, route cost +1)
    * state already seen -> POP back to it (BACKTRACK, route cost goes DOWN by the number popped)
    """
    cur = (int(state.player["x"]), int(state.player["y"]), str(state.player["timeline"]))
    stack = state.route_stack
    before = len(stack) - 1
    if cur in stack:
        idx = stack.index(cur)
        popped = len(stack) - 1 - idx
        del stack[idx + 1:]
        backtrack = True
    else:
        stack.append(cur)
        popped, backtrack = 0, False
    return {"backtrack": backtrack, "popped": popped, "route_cost_before": before, "route_cost": len(stack) - 1}


def _remaining(state: GameState) -> Optional[dict]:
    """BFS + A* shortest remaining route to the current objective (None when the game is over)."""
    if state.status != "playing":
        return None
    bfs, astar = plan_hint(state, "bfs"), plan_hint(state, "astar")
    return {"label": bfs["target_label"], "found": bfs["found"],
            "bfs": {"cost": bfs["path_cost"], "explored": bfs["explored_states"]},
            "astar": {"cost": astar["path_cost"], "explored": astar["explored_states"]}}


def ensure_baseline(state: GameState) -> None:
    """Remember the BFS remaining cost before the first action so the first +/- delta is correct."""
    if state.last_cost is None:
        rem = _remaining(state)
        if rem and rem["found"]:
            state.last_cost, state.last_target = rem["bfs"]["cost"], rem["label"]


def analyze_step(state: GameState, kind: str, action: str, prev: Tuple[int, int, str]) -> dict:
    """Describe what the AI did for the move that was just made (shown in the 'Search Log' panel).

    Forward step -> BFS (and A*) recomputed the shortest remaining path; route cost +1.
    Backtrack    -> DFS pops the route stack; route cost goes DOWN; BFS is re-run from the old state.
    """
    track = track_route(state)
    cur = (int(state.player["x"]), int(state.player["y"]), str(state.player["timeline"]))
    rem = _remaining(state)
    delta = None
    if rem and rem["found"]:
        if state.last_target == rem["label"] and state.last_cost is not None:
            delta = rem["bfs"]["cost"] - state.last_cost
        state.last_cost, state.last_target = rem["bfs"]["cost"], rem["label"]

    where = f"({prev[0]},{prev[1]}) {prev[2].upper()} -> ({cur[0]},{cur[1]}) {cur[2].upper()}"
    if track["backtrack"]:
        algo, op = "DFS", f"BACKTRACK: popped {track['popped']} state(s) off the route stack"
        head = (f"DFS backtrack {where}. Route cost {track['route_cost_before']} -> {track['route_cost']} "
                f"(-{track['popped']}).")
    else:
        algo, op = "BFS", "FORWARD: new state pushed on the route stack, BFS + A* re-run to the objective"
        verb = "Switched timeline" if kind == "switch" else "Moved"
        head = f"{verb} {where}. Route cost {track['route_cost_before']} -> {track['route_cost']} (+1)."
    tail = ""
    if rem and rem["found"]:
        d = "" if delta is None else f" ({'+' if delta > 0 else ''}{delta})"
        tail = (f" BFS shortest path to {rem['label']}: {rem['bfs']['cost']} steps{d}, {rem['bfs']['explored']} states explored."
                f" A*: {rem['astar']['cost']} steps, {rem['astar']['explored']} states explored.")
    elif state.status == "won":
        tail = " Mission completed - no further search needed."
    elif state.status == "lost":
        tail = " Out of moves - search stopped."
    return {
        "kind": kind, "action": action, "algorithm": algo, "operation": op,
        "from": {"x": prev[0], "y": prev[1], "timeline": prev[2]},
        "to": {"x": cur[0], "y": cur[1], "timeline": cur[2]},
        "backtrack": track["backtrack"], "popped": track["popped"],
        "route_cost_before": track["route_cost_before"], "route_cost": track["route_cost"],
        "moves_used": state.moves_used, "moves_remaining": state.moves_remaining,
        "target_label": rem["label"] if rem else None,
        "remaining": rem, "delta": delta,
        "message": head + tail,
    }


def start_event(state: GameState, kind: str = "start") -> dict:
    """First log entry of a new game / restart: the initial BFS + A* search to the first objective."""
    rem = _remaining(state)
    if rem and rem["found"]:
        state.last_cost, state.last_target = rem["bfs"]["cost"], rem["label"]
    lv = state.level_config
    head = (f"{'Mission restarted' if kind == 'restart' else 'Mission started'} - "
            f"crystal layout {state.layout_index + 1} of {lv['layout_count']}.")
    tail = ""
    if rem and rem["found"]:
        tail = (f" BFS shortest path to {rem['label']}: {rem['bfs']['cost']} steps, {rem['bfs']['explored']} states explored."
                f" A*: {rem['astar']['cost']} steps, {rem['astar']['explored']} states explored.")
    return {"kind": kind, "action": kind, "algorithm": "BFS",
            "operation": "INITIAL SEARCH: BFS (queue) and A* (priority queue) run from the start state",
            "backtrack": False, "popped": 0, "route_cost_before": 0, "route_cost": 0,
            "moves_used": state.moves_used, "moves_remaining": state.moves_remaining,
            "target_label": rem["label"] if rem else None, "remaining": rem, "delta": None,
            "message": head + tail}
