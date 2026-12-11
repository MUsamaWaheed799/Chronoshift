"""CHRONOSHIFT tests (single file): maps/layouts, BFS / A* / DFS, game rules, search log, API."""

import json
import random
import sys
from collections import deque
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ai
import maps
from game import GameManager, TIMELINES
from main import app

DIFFS = ("easy", "medium", "hard")
client = TestClient(app)


def replay(manager, game_id, actions):
    """Play a list of AI actions through the real game engine."""
    for a in actions:
        if a.startswith("switch_to_"):
            ok, msg, *_ = manager.switch_timeline(game_id, a[len("switch_to_"):])
        else:
            ok, msg, *_ = manager.move_player(game_id, a)
        assert ok, msg


# ----------------------------------------------------------------------------- maps / layouts
@pytest.mark.parametrize("d", DIFFS)
def test_five_distinct_layouts_per_difficulty(d):
    layouts = maps.CRYSTAL_LAYOUTS[d]
    assert len(layouts) == 5
    assert len({json.dumps(L, sort_keys=True) for L in layouts}) == 5


@pytest.mark.parametrize("d", DIFFS)
def test_every_layout_is_valid_and_solvable_within_move_limit(d):
    for i in range(maps.layout_count(d)):
        lv = maps.build_level(d, i)
        for tl, c in lv["crystals"].items():
            assert lv["timelines"][tl][c["y"]][c["x"]] == 2          # crystal sits on an open tile
        p = lv["portal"]
        assert lv["timelines"]["future"][p["y"]][p["x"]] != 1        # the Future endpoint is reachable
        a = ai.solve_normal_progression(lv, "astar")
        b = ai.solve_normal_progression(lv, "bfs")
        assert a["found"] and b["found"]
        assert a["path_cost"] == b["path_cost"] <= lv["moves_allowed"] - 5, (d, i, a["path_cost"])


@pytest.mark.parametrize("d", DIFFS)
def test_pick_layout_never_repeats_the_avoided_one(d):
    for avoid in range(5):
        assert all(maps.pick_layout(d, avoid=avoid) != avoid for _ in range(60))


def test_invalid_difficulty_rejected():
    with pytest.raises(ValueError):
        maps.build_level("impossible", 0)
    with pytest.raises(ValueError):
        GameManager().start_game("impossible")


# ----------------------------------------------------------------------------- algorithms
def reference_bfs(level, start, goal_xy_tl, unlocked):
    """Independent plain BFS on (x, y, timeline) used to cross-check the project's algorithms."""
    seen = {start[:3]: 0}
    q = deque([start[:3]])
    while q:
        cur = q.popleft()
        if cur == goal_xy_tl:
            return seen[cur]
        for _a, n in ai.get_neighbors((*cur, False, False, False), level, unlocked, set()):
            if n[:3] not in seen:
                seen[n[:3]] = seen[cur] + 1
                q.append(n[:3])
    return None


@pytest.mark.parametrize("d", DIFFS)
def test_bfs_and_astar_are_optimal_and_agree_with_reference(d):
    lv = maps.build_level(d, 0)
    unlocked = {t: True for t in TIMELINES}
    rng = random.Random(7)
    open_cells = [(x, y) for x in range(lv["width"]) for y in range(lv["height"])
                  if all(lv["timelines"][t][y][x] != 1 for t in TIMELINES)]
    for _ in range(25):
        (sx, sy), (tx, ty) = rng.sample(open_cells, 2)
        stl, ttl = rng.choice(TIMELINES), rng.choice(TIMELINES)
        start = (sx, sy, stl, False, False, False)
        goal = lambda s: s[:3] == (tx, ty, ttl)
        nb = lambda s: ai.get_neighbors(s, lv, unlocked, set())
        h = lambda s: ai.single_target_heuristic(s, tx, ty, ttl)
        b, a = ai.bfs_search(start, goal, nb), ai.astar_search(start, goal, nb, h)
        ref = reference_bfs(lv, start, (tx, ty, ttl), unlocked)
        assert b["found"] == a["found"] == (ref is not None)
        if ref is not None:
            assert b["path_cost"] == a["path_cost"] == ref
            assert a["explored_states"] <= b["explored_states"] + 5      # A* is not (much) worse


@pytest.mark.parametrize("d", DIFFS)
def test_dfs_finds_a_valid_but_not_shorter_path(d):
    lv = maps.build_level(d, 1)
    unlocked = {t: True for t in TIMELINES}
    start = (0, 0, "present", False, False, False)
    p = lv["portal"]
    goal = lambda s: s[:3] == (p["x"], p["y"], "present")
    nb = lambda s: ai.get_neighbors(s, lv, unlocked, set())
    dfs, bfs = ai.dfs_search(start, goal, nb), ai.bfs_search(start, goal, nb)
    assert dfs["found"] and bfs["found"]
    assert dfs["path_cost"] >= bfs["path_cost"]
    assert dfs["backtracks"] >= 0
    # replay the DFS path: every action must be a legal neighbour of the previous state
    cur = start
    for action in dfs["actions"]:
        nxt = dict(nb(cur)).get(action)
        assert nxt is not None
        cur = nxt
    assert goal(cur)


def test_dfs_reports_failure_when_goal_is_unreachable():
    lv = maps.build_level("easy", 0)
    res = ai.dfs_search((0, 0, "present", False, False, False), lambda s: False,
                        lambda s: ai.get_neighbors(s, lv, {"present": True, "past": False, "future": False}, set()))
    assert res["found"] is False and res["backtracks"] > 0


def test_astar_heuristic_is_admissible_on_a_whole_level():
    lv = maps.build_level("medium", 2)
    unlocked = {t: True for t in TIMELINES}
    tx, ty, ttl = 5, 3, "future"
    for x in range(lv["width"]):
        for y in range(lv["height"]):
            if lv["timelines"]["present"][y][x] == 1:
                continue
            true_cost = reference_bfs(lv, (x, y, "present", False, False, False), (tx, ty, ttl), unlocked)
            if true_cost is not None:
                assert ai.manhattan_with_switch(x, y, "present", tx, ty, ttl) <= true_cost


@pytest.mark.parametrize("d", DIFFS)
def test_full_mission_alternative_solvers_agree(d):
    lv = maps.build_level(d, 0)
    a, b = ai.solve_full_mission(lv, "astar"), ai.solve_full_mission(lv, "bfs")
    assert a["found"] and b["found"] and a["path_cost"] == b["path_cost"]


# ----------------------------------------------------------------------------- game rules
def new_game(d="easy", layout=0):
    m = GameManager()
    s = m.start_game(d, layout)
    return m, s


def test_start_state_and_invalid_actions_cost_nothing():
    m, s = new_game()
    assert (s.player["x"], s.player["y"], s.player["timeline"]) == (0, 0, "present")
    assert s.unlocked_timelines == {"present": True, "past": False, "future": False}
    assert m.move_player(s.game_id, "up")[0] is False                  # outside the map
    assert m.move_player(s.game_id, "sideways")[0] is False
    assert m.switch_timeline(s.game_id, "past")[0] is False            # locked
    assert s.moves_used == 0


def test_wall_blocks_movement():
    m, s = new_game()
    lv = s.level_config
    wall = next((x, y) for y in range(lv["height"]) for x in range(lv["width"])
                if lv["timelines"]["present"][y][x] == 1 and (x - 1 >= 0))
    s.player["x"], s.player["y"] = wall[0] - 1, wall[1]
    assert m.move_player(s.game_id, "right")[0] is False and s.moves_used == 0


@pytest.mark.parametrize("d", DIFFS)
def test_every_layout_can_be_won_by_replaying_ai_steps(d):
    for i in range(maps.layout_count(d)):
        m, s = new_game(d, i)
        sol = ai.solve_normal_progression(s.level_config, "astar")
        replay(m, s.game_id, sol["actions"])
        assert s.status == "won" and s.moves_used == sol["path_cost"]
        assert all(s.crystals.values())


def test_running_out_of_moves_loses_and_blocks_further_actions():
    m, s = new_game()
    for i in range(s.moves_allowed):
        m.move_player(s.game_id, "right" if i % 2 == 0 else "left")
    assert s.status == "lost" and s.moves_remaining == 0
    assert m.move_player(s.game_id, "right")[0] is False


def test_portal_locked_without_crystals():
    m, s = new_game()
    p = s.level_config["portal"]
    s.player.update(x=p["x"] - 1, y=p["y"])
    ok, msg, *_ = m.move_player(s.game_id, "right")
    assert ok and s.status == "playing" and "locked" in msg.lower()


def test_alternative_mode_penalty_between_20_and_25_and_unlocks_all():
    m, s = new_game()
    ok, penalty, can, _msg, _ = m.handle_alternative_mode(s.game_id, False)
    assert ok and can and 20 <= penalty <= 25 and s.moves_used == 0
    m.handle_alternative_mode(s.game_id, True)
    assert s.moves_used == penalty and all(s.unlocked_timelines.values())
    assert m.handle_alternative_mode(s.game_id, True)[0] is False      # cannot pay twice


# ----------------------------------------------------------------------------- new layout every run
@pytest.mark.parametrize("d", DIFFS)
def test_restart_and_new_games_always_change_the_crystal_layout(d):
    m = GameManager()
    s = m.start_game(d)
    seen = {s.layout_index}
    for _ in range(25):
        before = s.layout_index
        m.restart_game(s.game_id)
        assert s.layout_index != before
        assert s.moves_used == 0 and not any(s.crystals.values()) and s.status == "playing"
        seen.add(s.layout_index)
    assert len(seen) >= 4
    last = s.layout_index
    assert all(m.start_game(d).layout_index is not None for _ in range(3))
    firsts = [m.start_game(d).layout_index for _ in range(10)]
    assert all(a != b for a, b in zip(firsts, firsts[1:]))             # two games in a row never match
    assert last in range(5)


# ----------------------------------------------------------------------------- search log
def test_forward_step_is_bfs_and_backtrack_is_dfs_with_lower_route_cost():
    m, s = new_game("easy", 3)          # first crystal is far away, so the objective stays the same
    ai.ensure_baseline(s)
    events = []
    for direction in ("right", "right", "left"):                      # two forward, one back
        prev = (s.player["x"], s.player["y"], s.player["timeline"])
        ok, *_ = m.move_player(s.game_id, direction)
        assert ok
        events.append(ai.analyze_step(s, "move", direction, prev))
    f1, f2, back = events
    assert (f1["algorithm"], f1["route_cost_before"], f1["route_cost"]) == ("BFS", 0, 1)
    assert (f2["algorithm"], f2["route_cost_before"], f2["route_cost"]) == ("BFS", 1, 2)
    assert back["algorithm"] == "DFS" and back["backtrack"] is True
    assert (back["route_cost_before"], back["route_cost"], back["popped"]) == (2, 1, 1)
    assert "DFS backtrack" in back["message"]
    assert f1["remaining"]["bfs"]["cost"] == f1["remaining"]["astar"]["cost"]
    assert f1["delta"] in (-1, 1)


def test_remaining_cost_matches_bfs_hint():
    m, s = new_game("medium", 3)
    ev = ai.start_event(s)
    assert ev["remaining"]["bfs"]["cost"] == ai.plan_hint(s, "bfs")["path_cost"]
    assert ev["remaining"]["astar"]["explored"] <= ev["remaining"]["bfs"]["explored"]


def test_click_move_walks_every_tile_and_triggers_rift_on_the_way():
    m, s = new_game("easy", 0)
    lv = s.level_config
    s.progression_stage = "discover_past_crystal"                     # pretend crystal 1 is done
    s.crystals["present"] = True
    rift = lv["crystals"]["past"]
    # stand 2 tiles before the rift (same row) if possible, then click BEYOND the rift
    row = lv["timelines"]["present"][rift["y"]]
    if rift["x"] + 1 < lv["width"] and row[rift["x"] + 1] != 1 and rift["x"] - 1 >= 0 and row[rift["x"] - 1] != 1:
        s.player.update(x=rift["x"] - 1, y=rift["y"])
        log = []
        ok, msg, st, note = m.move_player_to(s.game_id, rift["x"] + 1, rift["y"], ["right", "right"],
                                             on_step=lambda k, a, p: log.append((k, a, p)))
        assert ok and len(log) == 2 and s.moves_used == 2
        assert s.unlocked_timelines["past"] is True and "rift" in msg.lower()


def test_click_move_rejects_unreachable_too_far_and_same_tile():
    m, s = new_game()
    assert m.move_player_to(s.game_id, 0, 0, [])[0] is False
    assert m.move_player_to(s.game_id, 3, 3, None)[0] is False
    assert m.move_player_to(s.game_id, 3, 3, ["right"] * (s.moves_remaining + 1))[0] is False
    assert s.moves_used == 0


# ----------------------------------------------------------------------------- API
def api_start(d="easy"):
    r = client.post("/game/start", json={"difficulty": d}).json()
    return r["game_state"]["game_id"], r


def test_api_start_returns_search_log_and_layout():
    gid, r = api_start()
    assert r["log"][0]["kind"] == "start" and r["log"][0]["remaining"]["found"]
    assert r["game_state"]["layout"]["count"] == 5
    assert client.get("/").status_code == 200 and "HINT" in client.get("/").text


def test_api_restart_changes_layout_and_resets():
    gid, r = api_start("hard")
    first = r["game_state"]["layout"]["number"]
    client.post("/game/move", json={"game_id": gid, "direction": "right"})
    r2 = client.post("/game/restart", json={"game_id": gid}).json()
    assert r2["game_state"]["layout"]["number"] != first
    assert r2["game_state"]["moves_used"] == 0 and r2["log"][0]["kind"] == "restart"


def test_api_move_switch_and_click_move_produce_log_events():
    gid, _ = api_start()
    ok = client.post("/game/move", json={"game_id": gid, "direction": "right"}).json()
    assert ok["success"] and len(ok["log"]) == 1 and ok["log"][0]["algorithm"] == "BFS"
    back = client.post("/game/move", json={"game_id": gid, "direction": "left"}).json()
    assert back["log"][0]["algorithm"] == "DFS" and back["log"][0]["route_cost"] == 0
    bad = client.post("/game/move", json={"game_id": gid, "direction": "up"}).json()
    assert bad["success"] is False and bad["log"] == []
    locked = client.post("/game/switch-timeline", json={"game_id": gid, "timeline": "future"}).json()
    assert locked["success"] is False and locked["log"] == []
    click = client.post("/game/move-to", json={"game_id": gid, "x": 2, "y": 0}).json()
    assert click["success"] and len(click["log"]) == 2            # 2 tiles walked = 2 log events
    assert click["game_state"]["moves_used"] == 4                 # right + left earlier, then 2 steps
    assert click["game_state"]["player"]["x"] == 2


def test_api_hints_for_all_three_algorithms_cost_no_moves():
    gid, _ = api_start("medium")
    costs = {}
    for algo in ("bfs", "astar", "dfs"):
        r = client.post("/game/hint", json={"game_id": gid, "algorithm": algo})
        assert r.status_code == 200 and r.json()["found"]
        costs[algo] = r.json()["path_cost"]
    assert costs["bfs"] == costs["astar"] <= costs["dfs"]
    assert client.post("/game/hint", json={"game_id": gid, "algorithm": "dfs"}).json()["dfs_details"]["backtracks"] >= 0
    assert client.get(f"/game/state/{gid}").json()["game_state"]["moves_used"] == 0
    assert client.post("/game/hint", json={"game_id": gid, "algorithm": "xyz"}).status_code == 400


def test_api_errors_and_alternative_mode():
    assert client.post("/game/start", json={"difficulty": "nope"}).status_code == 400
    assert client.post("/game/move", json={"game_id": "missing", "direction": "up"}).status_code == 404
    gid, _ = api_start()
    prev = client.post("/game/alternative-mode", json={"game_id": gid, "confirm": False}).json()
    assert 20 <= prev["penalty"] <= 25 and prev["game_state"]["moves_used"] == 0
    done = client.post("/game/alternative-mode", json={"game_id": gid, "confirm": True}).json()
    assert done["success"] and all(done["game_state"]["unlocked_timelines"].values())
    sw = client.post("/game/switch-timeline", json={"game_id": gid, "timeline": "past"}).json()
    assert sw["success"] and sw["log"][0]["kind"] == "switch"
