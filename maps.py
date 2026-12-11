"""CHRONOSHIFT level data: wall maps + 5 crystal layouts per difficulty (single file).

Tile legend (as in the spec):  0 = open path, 1 = wall, 2 = energy crystal, 3 = final portal, 4 = player start.

How this file works
-------------------
* SETTINGS         : grid size, move budget and portal position of each difficulty.
* WALLS            : the wall pattern of the Past / Present / Future grid of each difficulty.
                     Walls never change, so a level always "feels" the same.
* CRYSTAL_LAYOUTS  : 5 different crystal combinations per difficulty, (x, y) of the Past / Present /
                     Future crystal.  Every new game / restart / play-again picks a DIFFERENT layout
                     (pick_layout), so a player cannot memorise where the crystals are.
                     Every layout is proven solvable inside the move limit (tests/test_chronoshift.py).
* build_level      : walls + one layout  ->  the level dictionary used by the game engine and the AI.

Story rule used by the engine: the Past crystal's (x, y) is also the hidden time-rift tile in the
Present grid, and the Future crystal's (x, y) is the hidden rift tile in the Past grid.
"""

import copy
import random

CAPTIONS = {
    "past": "Ancient ruins / Timeline 01",
    "present": "Broken metropolis / Timeline 02",
    "future": "Neon frontier / Timeline 03",
}

# Static settings per difficulty (grid size, move budget, portal position).
SETTINGS = {
    "easy": {"label": "Explorer", "width": 8, "height": 6, "moves_allowed": 120, "portal": {"x": 7, "y": 5, "timeline": "present"}},
    "medium": {"label": "Chrononaut", "width": 10, "height": 8, "moves_allowed": 85, "portal": {"x": 9, "y": 7, "timeline": "present"}},
    "hard": {"label": "Time Master", "width": 12, "height": 9, "moves_allowed": 65, "portal": {"x": 11, "y": 8, "timeline": "present"}},
}

# Wall layouts of the three timelines (rows = y, columns = x).
WALLS = {
    "easy": {
        "past": [
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
        ],
        "present": [
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1, 0, 0, 0],
        ],
        "future": [
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
        ],
    },
    "medium": {
        "past": [
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 1, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 1],
            [1, 0, 1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
        ],
        "present": [
            [0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0, 1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 1, 1, 1, 0, 1],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 1, 1, 0],
            [0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        ],
        "future": [
            [0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 0, 1, 1, 0, 1, 0, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
            [0, 1, 0, 0, 0, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 1, 1, 1],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 1, 1, 0, 1, 0, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
    },
    "hard": {
        "past": [
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1],
            [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1],
            [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        "present": [
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
            [1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            [1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        ],
        "future": [
            [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1],
            [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
            [1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0],
        ],
    },
}

# 5 crystal combinations per difficulty: (x, y) of the Past / Present / Future crystal.
CRYSTAL_LAYOUTS = {
    "easy": [
        {"past": (1, 4), "present": (1, 0), "future": (0, 4)},
        {"past": (5, 4), "present": (2, 2), "future": (7, 2)},
        {"past": (1, 0), "present": (4, 2), "future": (4, 3)},
        {"past": (7, 2), "present": (6, 0), "future": (4, 5)},
        {"past": (0, 1), "present": (7, 3), "future": (1, 0)},
    ],
    "medium": [
        {"past": (4, 6), "present": (0, 2), "future": (2, 0)},
        {"past": (7, 3), "present": (0, 6), "future": (4, 7)},
        {"past": (2, 0), "present": (7, 3), "future": (2, 7)},
        {"past": (9, 0), "present": (9, 4), "future": (5, 2)},
        {"past": (0, 7), "present": (8, 2), "future": (8, 5)},
    ],
    "hard": [
        {"past": (3, 0), "present": (9, 7), "future": (10, 2)},
        {"past": (6, 6), "present": (8, 2), "future": (2, 7)},
        {"past": (2, 4), "present": (7, 1), "future": (9, 4)},
        {"past": (0, 8), "present": (5, 8), "future": (3, 0)},
        {"past": (11, 5), "present": (5, 6), "future": (4, 7)},
    ],
}


def layout_count(difficulty: str) -> int:
    return len(CRYSTAL_LAYOUTS[difficulty])


def pick_layout(difficulty: str, avoid=None) -> int:
    """Random layout index, never the one in `avoid` (so two games in a row always differ)."""
    choices = [i for i in range(layout_count(difficulty)) if i != avoid]
    return random.choice(choices)


def build_level(difficulty: str, layout_index: int) -> dict:
    """Return a fresh level dictionary = walls + the chosen crystal layout."""
    key = difficulty.strip().lower()
    if key not in SETTINGS:
        raise ValueError(f"Invalid difficulty '{difficulty}'. Choose from: easy, medium, hard.")
    cfg = copy.deepcopy(SETTINGS[key])
    layout = CRYSTAL_LAYOUTS[key][layout_index]
    timelines = copy.deepcopy(WALLS[key])
    crystals = {}
    for tl, (x, y) in layout.items():
        crystals[tl] = {"x": x, "y": y}
        timelines[tl][y][x] = 2                      # crystal tile
    timelines["present"][0][0] = 4                   # player start tile
    p = cfg["portal"]
    timelines["present"][p["y"]][p["x"]] = 3         # final portal tile
    cfg.update(
        difficulty=key,
        start={"x": 0, "y": 0, "timeline": "present"},
        crystals=crystals,
        captions=dict(CAPTIONS),
        timelines=timelines,
        layout_index=layout_index,
        layout_count=len(CRYSTAL_LAYOUTS[key]),
    )
    return cfg
