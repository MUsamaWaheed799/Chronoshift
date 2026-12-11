# CHRONOSHIFT – project notes (v2)

## Run
```
pip install -r requirements.txt
uvicorn main:app --reload        # open http://127.0.0.1:8000
python -m pytest tests -q        # 41 tests
```

## Files (only 4 Python files + 1 test file)
| File | What it contains |
|---|---|
| `maps.py` | Wall grids of Past/Present/Future for easy/medium/hard, **5 crystal layouts per difficulty**, `pick_layout()` (never the same layout twice in a row), `build_level()` |
| `game.py` | Rule helpers (`validate_move`, `validate_switch`), `GameState`, `GameManager` (start, restart, move, click-move, switch, alternative mode, win/loss) |
| `ai.py` | `bfs_search`, `astar_search`, `dfs_search`, heuristics, hint planner, route stack + `analyze_step` (the live search log) |
| `main.py` | FastAPI schemas + routes (+ serves the HTML) |
| `chronoshift_game.html` | Whole frontend |
| `tests/test_chronoshift.py` | All tests |

The AI imports the player's own `validate_move` / `validate_switch`, so it can never break a rule.

## The three algorithms (state = `(x, y, timeline, past, present, future)`, every action costs 1)
* **BFS** – FIFO queue (`deque`), visited = parent dictionary. First goal popped = shortest path.
* **A\*** – priority queue (`heapq`) ordered by `f = g + h`; `h` = Manhattan distance + 1 if the timeline must change.
  Admissible *and* consistent (one action changes h by at most 1) -> same optimal cost as BFS, fewer states.
* **DFS** – explicit stack of `(state, action, neighbour-iterator)`; when a state has no unvisited neighbour it is
  popped (= **backtrack**). Finds a path, not necessarily the shortest.

## What the live search log shows
* Forward step (new state) -> **BFS** (+A*) re-run, route cost **+1**.
* Step back onto a state already on your route -> **DFS backtrack**: the route stack is popped, route cost goes **down**.
* Click-to-move walks the BFS route tile by tile, so every tile gets its own log line and events on the way
  (rifts, crystals) trigger like a keyboard walk.

## Crystal layouts
5 layouts per difficulty, found by search and verified by A* **and** BFS in story order:
easy cost 21-39 (limit 120), medium 37-47 (limit 85), hard 50-56 (limit 65).
Start, Restart and Play Again always choose a different layout.
