# CHRONOSHIFT

A puzzle adventure game across three timelines (Past, Present and Future), with BFS, A* and DFS search. Built with Python (FastAPI) and HTML/JavaScript as an Artificial Intelligence PBL project.

## How to play
Start in the Present, collect the three energy crystals, then reach the portal before you run out of moves. Timelines unlock as you progress.

## Features
- A different map for each timeline
- Easy, medium and hard difficulty, with 5 crystal layouts each
- Hints using BFS, A* or DFS
- Click-to-move and a live search log

## Getting started
```bash
git clone https://github.com/MUsamaWaheed799/Chronoshift.git
cd Chronoshift
pip install -r requirements.txt
uvicorn main:app --reload
```
Then open http://127.0.0.1:8000

## Search algorithms
| Algorithm | How it works | Shortest path? |
|---|---|---|
| BFS | Explores level by level using a queue | Yes |
| A* | Uses Manhattan distance plus a timeline-switch cost | Yes |
| DFS | Goes deep and backtracks | Not guaranteed |

## Project structure
| File | Purpose |
|---|---|
| `main.py` | FastAPI routes |
| `game.py` | Game rules and state |
| `ai.py` | Search algorithms and hints |
| `maps.py` | Maps and crystal layouts |
| `chronoshift_game.html` | Frontend |
| `tests/` | Tests |

## Tests
```bash
python -m pytest tests -q
```
