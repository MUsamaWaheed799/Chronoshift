"""CHRONOSHIFT game engine: rules, game state and session manager (single file).

Sections
--------
1. Rule helpers      - bounds / wall checks, movement and timeline-switch validation
2. GameState         - the official state kept by the backend for each session
3. GameManager       - start / move / click-move / switch / alternative mode / restart + win-loss logic

Nothing here imports the AI code. The AI (ai.py) imports the SAME rule helpers from this file,
so the AI can never do something that the player is not allowed to do.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
from uuid import uuid4

import maps

TIMELINES = ("past", "present", "future")
# (dx, dy) for every movement direction. y grows downward (row index).
DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
MAX_SESSIONS = 300          # oldest sessions are dropped beyond this (keeps server memory bounded)


# --------------------------------------------------------------------------------------
# 1. RULE HELPERS
# --------------------------------------------------------------------------------------
def in_bounds(level: dict, x: int, y: int) -> bool:
    return 0 <= x < level["width"] and 0 <= y < level["height"]


def is_walkable(level: dict, x: int, y: int, timeline: str) -> bool:
    """True when (x, y) is inside the grid and is not a wall in the given timeline."""
    if timeline not in level["timelines"] or not in_bounds(level, x, y):
        return False
    return level["timelines"][timeline][y][x] != 1


def validate_move(level: dict, x: int, y: int, timeline: str, direction: str) -> Tuple[bool, int, int, str]:
    """One grid step. Returns (valid, new_x, new_y, message)."""
    d = direction.strip().lower()
    if d not in DIRECTIONS:
        return False, x, y, f"Invalid direction '{direction}'. Allowed: up, down, left, right."
    dx, dy = DIRECTIONS[d]
    nx, ny = x + dx, y + dy
    if not in_bounds(level, nx, ny):
        return False, x, y, "Cannot move outside the map boundaries."
    if not is_walkable(level, nx, ny, timeline):
        return False, x, y, "A wall blocks your path. Choose another direction."
    return True, nx, ny, "Player moved successfully."


def validate_switch(level: dict, x: int, y: int, current: str, target: str,
                    unlocked: Optional[Dict[str, bool]] = None) -> Tuple[bool, str]:
    """Switch timeline keeping the same (x, y). Must be unlocked, different, and not a wall there."""
    t = target.strip().lower()
    if t not in TIMELINES:
        return False, f"Invalid timeline '{target}'. Allowed: past, present, future."
    if unlocked is not None and not unlocked.get(t, False):
        return False, (f"The {t.capitalize()} timeline is locked. Follow the crystal progression "
                       f"to unlock it, or use Alternative Exploration Mode.")
    if t == current:
        return False, f"You are already in the {t} timeline."
    if not is_walkable(level, x, y, t):
        return False, f"Cannot switch to {t}: your current position ({x}, {y}) is blocked by a wall there."
    return True, f"Shifted into the {t} timeline."


# --------------------------------------------------------------------------------------
# 2. GAME STATE
# --------------------------------------------------------------------------------------
@dataclass
class GameState:
    """Everything the backend knows about one running game."""

    game_id: str
    difficulty: str
    level_config: dict
    layout_index: int = 0
    status: str = "playing"                      # playing | won | lost
    player: Dict[str, object] = field(default_factory=dict)
    crystals: Dict[str, bool] = field(default_factory=lambda: {t: False for t in TIMELINES})
    exploration_mode: str = "normal"             # normal | alternative
    unlocked_timelines: Dict[str, bool] = field(
        default_factory=lambda: {"present": True, "past": False, "future": False})
    progression_stage: str = "collect_present_crystal"
    reached_future_endpoint: bool = False
    alternative_penalty_paid: int = 0
    moves_allowed: int = 0
    moves_used: int = 0
    moves_remaining: int = 0
    portal_unlocked: bool = False
    result: Optional[str] = None                 # None | win | loss
    last_action: Optional[str] = None
    failure_reason: Optional[str] = None
    # --- bookkeeping used by the AI move log (see ai.track_route / ai.analyze_step) ---
    route_stack: List[Tuple[int, int, str]] = field(default_factory=list)   # DFS route stack
    last_cost: Optional[int] = None              # last BFS remaining cost (for +/- deltas)
    last_target: Optional[str] = None

    def to_search_state(self) -> Tuple[int, int, str, bool, bool, bool]:
        """The 6-tuple state used by BFS / A* / DFS (see spec section 10)."""
        return (int(self.player["x"]), int(self.player["y"]), str(self.player["timeline"]),
                bool(self.crystals["past"]), bool(self.crystals["present"]), bool(self.crystals["future"]))

    def to_dict(self) -> dict:
        lv = self.level_config
        return {
            "game_id": self.game_id,
            "difficulty": self.difficulty,
            "status": self.status,
            "exploration_mode": self.exploration_mode,
            "unlocked_timelines": dict(self.unlocked_timelines),
            "progression_stage": self.progression_stage,
            "reached_future_endpoint": self.reached_future_endpoint,
            "alternative_penalty_paid": self.alternative_penalty_paid,
            "player": {"x": int(self.player["x"]), "y": int(self.player["y"]),
                       "timeline": str(self.player["timeline"])},
            "crystals": dict(self.crystals),
            "moves_allowed": self.moves_allowed,
            "moves_used": self.moves_used,
            "moves_remaining": self.moves_remaining,
            "portal_unlocked": self.portal_unlocked,
            "result": self.result,
            "last_action": self.last_action,
            "failure_reason": self.failure_reason,
            "layout": {"number": self.layout_index + 1, "count": lv["layout_count"]},
            "route_cost": max(0, len(self.route_stack) - 1),
            "route": [list(p) for p in self.route_stack],      # DFS route stack (drawn as a trail)
            "map_config": {
                "label": lv["label"], "width": lv["width"], "height": lv["height"],
                "portal": lv["portal"], "crystals_positions": lv["crystals"],
                "captions": lv["captions"], "timelines": lv["timelines"],
            },
        }


# --------------------------------------------------------------------------------------
# 3. GAME MANAGER
# --------------------------------------------------------------------------------------
StepCallback = Callable[[str, str, Tuple[int, int, str]], None]


class GameManager:
    """Stores all sessions and enforces every CHRONOSHIFT rule on the server."""

    def __init__(self) -> None:
        self._games: Dict[str, GameState] = {}
        self._last_layout: Dict[str, int] = {}   # last layout used per difficulty

    # ---- lifecycle -------------------------------------------------------------
    def start_game(self, difficulty: str, layout_index: Optional[int] = None) -> GameState:
        """New session. A random crystal layout is chosen (different from the previous game)."""
        key = difficulty.strip().lower()
        if key not in maps.SETTINGS:
            raise ValueError(f"Invalid difficulty '{difficulty}'. Choose from: easy, medium, hard.")
        if layout_index is None:
            layout_index = maps.pick_layout(key, avoid=self._last_layout.get(key))
        self._last_layout[key] = layout_index
        state = GameState(game_id=uuid4().hex[:12], difficulty=key, level_config={})
        self._reset(state, layout_index)
        state.last_action = "start"
        self._games[state.game_id] = state
        while len(self._games) > MAX_SESSIONS:           # drop the oldest session
            self._games.pop(next(iter(self._games)))
        return state

    def restart_game(self, game_id: str, layout_index: Optional[int] = None) -> GameState:
        """Restart: everything resets and the crystals move to a NEW layout."""
        state = self.get_game(game_id)
        if layout_index is None:
            layout_index = maps.pick_layout(state.difficulty, avoid=state.layout_index)
        self._last_layout[state.difficulty] = layout_index
        self._reset(state, layout_index)
        state.last_action = "restart"
        return state

    def get_game(self, game_id: str) -> GameState:
        if game_id not in self._games:
            raise KeyError(f"Game session '{game_id}' was not found.")
        return self._games[game_id]

    @staticmethod
    def _reset(state: GameState, layout_index: int) -> None:
        level = maps.build_level(state.difficulty, layout_index)
        start = level["start"]
        state.level_config = level
        state.layout_index = layout_index
        state.status = "playing"
        state.player = {"x": start["x"], "y": start["y"], "timeline": start["timeline"]}
        state.crystals = {t: False for t in TIMELINES}
        state.exploration_mode = "normal"
        state.unlocked_timelines = {"present": True, "past": False, "future": False}
        state.progression_stage = "collect_present_crystal"
        state.reached_future_endpoint = False
        state.alternative_penalty_paid = 0
        state.moves_allowed = state.moves_remaining = int(level["moves_allowed"])
        state.moves_used = 0
        state.portal_unlocked = False
        state.result = state.last_action = state.failure_reason = None
        state.route_stack = [(start["x"], start["y"], start["timeline"])]
        state.last_cost = state.last_target = None

    # ---- player actions --------------------------------------------------------
    def move_player(self, game_id: str, direction: str) -> Tuple[bool, str, GameState, Optional[str]]:
        """One step. Returns (success, message, state, notification). Invalid = 0 moves used."""
        state = self.get_game(game_id)
        if state.status != "playing":
            return False, f"Game is already over ({state.status}). Restart or start a new game.", state, None
        ok, nx, ny, msg = validate_move(state.level_config, int(state.player["x"]), int(state.player["y"]),
                                        str(state.player["timeline"]), direction)
        if not ok:
            return False, msg, state, None
        state.player["x"], state.player["y"] = nx, ny
        self._spend(state, 1)
        state.last_action = f"move:{direction.strip().lower()}"
        message, note = self._after_action(state, msg)
        return True, message, state, note

    def move_player_to(self, game_id: str, tx: int, ty: int, route: Optional[List[str]],
                       on_step: Optional[StepCallback] = None) -> Tuple[bool, str, GameState, Optional[str]]:
        """Click-to-move: walk the BFS `route` ONE TILE AT A TIME (cost = number of steps).

        Every step goes through move_player(), so rifts, crystals, the portal and win / loss are
        triggered on the way exactly like a keyboard walk. `on_step(kind, action, previous_state)`
        is called after each accepted step (used by main.py to write the search log).
        """
        state = self.get_game(game_id)
        if state.status != "playing":
            return False, f"Game is already over ({state.status}). Restart or start a new game.", state, None
        if (tx, ty) == (int(state.player["x"]), int(state.player["y"])):
            return False, "You are already on that block.", state, None
        if route is None:
            return False, "No open path to that block in this timeline.", state, None
        if len(route) > state.moves_remaining:
            return False, (f"Not enough moves: that block is {len(route)} moves away, "
                           f"only {state.moves_remaining} left."), state, None
        notes: List[str] = []
        steps = 0
        for direction in route:
            prev = (int(state.player["x"]), int(state.player["y"]), str(state.player["timeline"]))
            ok, _msg, _st, note = self.move_player(game_id, direction)
            if not ok:
                break
            steps += 1
            if on_step:
                on_step("move", direction, prev)
            if note and note not in notes:
                notes.append(note)
            if state.status != "playing":
                break
        message = " ".join(notes) if notes else f"Moved to ({state.player['x']}, {state.player['y']}) for {steps} moves."
        return steps > 0, message, state, (" ".join(notes) if notes else None)

    def switch_timeline(self, game_id: str, target: str) -> Tuple[bool, str, GameState, Optional[str]]:
        """Switch timeline at the same (x, y). Costs 1 move when accepted."""
        state = self.get_game(game_id)
        if state.status != "playing":
            return False, f"Game is already over ({state.status}). Restart or start a new game.", state, None
        ok, msg = validate_switch(state.level_config, int(state.player["x"]), int(state.player["y"]),
                                  str(state.player["timeline"]), target, state.unlocked_timelines)
        if not ok:
            return False, msg, state, msg
        t = target.strip().lower()
        state.player["timeline"] = t
        self._spend(state, 1)
        state.last_action = f"switch:{t}"
        message, note = self._after_action(state, msg)
        return True, message, state, note

    # ---- alternative exploration mode -------------------------------------------
    @staticmethod
    def alternative_penalty(state: GameState) -> int:
        """Dynamic 20-25 move price for unlocking all timelines at once."""
        penalty = 25 - 2 * sum(state.crystals.values())
        ratio = state.moves_remaining / state.moves_allowed if state.moves_allowed else 0.0
        if ratio < 0.35:
            penalty -= 2
        elif ratio < 0.65:
            penalty -= 1
        return max(20, min(25, penalty))

    def handle_alternative_mode(self, game_id: str, confirm: bool) -> Tuple[bool, int, bool, str, GameState]:
        """confirm=False previews the penalty, confirm=True pays it and unlocks everything."""
        state = self.get_game(game_id)
        if state.status != "playing":
            return False, 0, False, f"Game is already over ({state.status}). Restart to try again.", state
        if state.exploration_mode == "alternative":
            return False, 0, False, "Alternative Exploration Mode is already unlocked for this mission.", state
        penalty = self.alternative_penalty(state)
        can_afford = state.moves_remaining >= penalty
        if not confirm:
            if can_afford:
                msg = (f"Alternative Exploration Mode unlocks Past, Present and Future immediately for a "
                       f"{penalty}-move penalty (moves left: {state.moves_remaining} -> "
                       f"{state.moves_remaining - penalty}). Confirm?")
            else:
                msg = (f"Alternative Exploration Mode needs {penalty} moves but only "
                       f"{state.moves_remaining} remain.")
            return True, penalty, can_afford, msg, state
        if not can_afford:
            return False, penalty, False, f"Rejected: {penalty}-move penalty exceeds your {state.moves_remaining} remaining moves.", state
        self._spend(state, penalty)
        state.exploration_mode = "alternative"
        state.alternative_penalty_paid = penalty
        state.unlocked_timelines = {t: True for t in TIMELINES}
        state.last_action = f"alternative_mode:-{penalty}"
        if state.moves_remaining <= 0:
            self._lose(state, "Move allowance reached zero after paying the Alternative Exploration penalty.")
            return True, penalty, True, f"Deducted {penalty} moves. No moves remain - mission failed.", state
        return True, penalty, True, (f"Alternative Exploration Mode unlocked! {penalty} moves deducted. "
                                     f"Switch freely between Past, Present and Future."), state

    # ---- internal rule helpers ---------------------------------------------------
    @staticmethod
    def _spend(state: GameState, n: int) -> None:
        state.moves_used += n
        state.moves_remaining -= n

    @staticmethod
    def _lose(state: GameState, reason: str) -> None:
        state.status, state.result, state.failure_reason = "lost", "loss", reason

    @staticmethod
    def _collect_crystal(state: GameState) -> Optional[str]:
        """Collect the crystal under the player. Normal mode: only in story order."""
        tl = str(state.player["timeline"])
        pos = state.level_config["crystals"][tl]
        if (state.player["x"], state.player["y"]) != (pos["x"], pos["y"]) or state.crystals[tl]:
            return None
        if state.exploration_mode == "normal" and state.progression_stage != f"collect_{tl}_crystal":
            return None
        state.crystals[tl] = True
        return tl

    @staticmethod
    def _check_rift(state: GameState) -> Optional[str]:
        """Walking onto a hidden time-rift tile unlocks the next timeline (normal mode only)."""
        if state.exploration_mode != "normal":
            return None
        tl, x, y = str(state.player["timeline"]), state.player["x"], state.player["y"]
        crystals = state.level_config["crystals"]
        if state.progression_stage == "discover_past_crystal" and tl == "present" \
                and (x, y) == (crystals["past"]["x"], crystals["past"]["y"]):
            state.unlocked_timelines["past"] = True
            state.progression_stage = "collect_past_crystal"
            return "Time rift found! Your Past is unlocked - switch to the Past timeline and collect the second crystal."
        if state.progression_stage == "discover_future_crystal" and tl == "past" \
                and (x, y) == (crystals["future"]["x"], crystals["future"]["y"]):
            state.unlocked_timelines["future"] = True
            state.progression_stage = "collect_future_crystal"
            return "Time rift found! Your Future is unlocked - switch to the Future timeline and collect the third crystal."
        return None

    def _after_action(self, state: GameState, default_message: str) -> Tuple[str, Optional[str]]:
        """Crystal pickup -> rift unlock -> portal unlock -> endpoint -> win / loss."""
        messages: List[str] = []
        note: Optional[str] = None
        normal = state.exploration_mode == "normal"

        collected = self._collect_crystal(state)
        if collected:
            if normal:
                nxt = {"present": ("discover_past_crystal", "First crystal collected in Present! The Past is still locked - walk the Present grid to find the time rift that unlocks it."),
                       "past": ("discover_future_crystal", "Second crystal collected in Past! The Future is still locked - walk the Past grid to find the time rift that unlocks it."),
                       "future": ("reach_future_endpoint", "Third crystal collected in Future! Proceed to the final endpoint in the Future timeline.")}[collected]
                state.progression_stage = nxt[0]
                msg = nxt[1]
            else:
                msg = f"{collected.capitalize()} energy crystal collected!"
            messages.append(msg)
            note = msg

        rift = self._check_rift(state)
        if rift:
            messages.append(rift)
            note = rift

        if not state.portal_unlocked and all(state.crystals.values()):
            state.portal_unlocked = True
            if not normal:
                m = "All 3 crystals collected! Reach the unlocked portal in the Present timeline."
                messages.append(m)
                note = m

        portal = state.level_config["portal"]
        at_xy = (state.player["x"], state.player["y"]) == (portal["x"], portal["y"])
        tl = str(state.player["timeline"])

        if at_xy and tl == "future" and state.portal_unlocked and not state.reached_future_endpoint:
            state.reached_future_endpoint = True
            if normal:
                state.progression_stage = "return_present_endpoint"
            m = "Final endpoint reached in Future! Switch back to the Present timeline to complete the mission."
            messages.append(m)
            note = m

        if at_xy and tl == portal["timeline"]:
            if state.portal_unlocked and (not normal or state.reached_future_endpoint):
                state.status, state.result = "won", "win"
                if normal:
                    state.progression_stage = "completed"
                win = "All three crystals verified at the Present endpoint! Timeline restored - mission completed!"
                return win, win
            if not state.portal_unlocked:
                m = "The final portal is locked. Collect all three energy crystals first."
            elif normal:
                m = "Proceed to the final endpoint in the Future timeline first, then return to Present."
            else:
                m = ""
            if m:
                messages.append(m)
                note = m

        if state.moves_remaining <= 0:
            self._lose(state, "Allowed moves reached zero before reaching the unlocked portal.")
            loss = "Mission failed: move allowance exhausted before completing the objective."
            return loss, loss

        return (" ".join(messages) if messages else default_message), note
