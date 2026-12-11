"""CHRONOSHIFT FastAPI app: request schemas + routes + search-log wiring (single file).

Run:   uvicorn main:app --reload      then open  http://127.0.0.1:8000

Every action endpoint returns the new game state PLUS `log`: a list of search-log events written by
ai.analyze_step (one per tile walked, so a click-to-move of 5 tiles returns 5 events).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import ai
from game import GameManager

FRONTEND_FILE = Path(__file__).resolve().parent / "chronoshift_game.html"


# --------------------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------------------
class StartGameRequest(BaseModel):
    difficulty: str = Field(..., examples=["easy"])


class GameIdRequest(BaseModel):
    game_id: str


class MoveRequest(GameIdRequest):
    direction: str = Field(..., examples=["right"])


class MoveToRequest(GameIdRequest):
    x: int
    y: int


class SwitchTimelineRequest(GameIdRequest):
    timeline: str = Field(..., examples=["past"])


class HintRequest(GameIdRequest):
    algorithm: str = Field("bfs", examples=["bfs", "astar", "dfs"])


class AlternativeModeRequest(GameIdRequest):
    confirm: bool = False


class GameResponse(BaseModel):
    success: bool
    message: str
    notification: Optional[str] = None
    game_state: Dict[str, Any]
    log: List[Dict[str, Any]] = []


class AlternativeModeResponse(BaseModel):
    success: bool
    penalty: int
    can_afford: bool
    message: str
    game_state: Dict[str, Any]


class HintResponse(BaseModel):
    found: bool
    algorithm: str
    start_state: Dict[str, Any]
    target_state: Optional[Dict[str, Any]]
    target_label: str
    path: List[List[Any]]
    actions: List[str]
    next_action: Optional[str]
    explored_states: int
    path_cost: int
    message: str
    astar_details: Optional[Dict[str, Any]] = None
    dfs_details: Optional[Dict[str, Any]] = None


# --------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------
router = APIRouter(prefix="/game", tags=["game"])
manager = GameManager()          # all game sessions live in this object (in memory)


def _state(game_id: str):
    try:
        return manager.get_game(game_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/start", response_model=GameResponse)
def start_game(payload: StartGameRequest) -> GameResponse:
    """New game: random crystal layout, only Present unlocked."""
    try:
        state = manager.start_game(payload.difficulty)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return GameResponse(
        success=True,
        message="Mission initialized in Present. Collect the first crystal (Past & Future locked).",
        notification=f"Mission started! Crystal layout {state.layout_index + 1} of {state.level_config['layout_count']}.",
        game_state=state.to_dict(), log=[ai.start_event(state, "start")])


@router.post("/restart", response_model=GameResponse)
def restart_game(payload: GameIdRequest) -> GameResponse:
    """Restart: everything resets and the crystals jump to a NEW layout."""
    _state(payload.game_id)
    state = manager.restart_game(payload.game_id)
    return GameResponse(
        success=True,
        message="Mission restarted in Present. The crystals have moved - find them again!",
        notification=f"Mission restarted with NEW crystal layout {state.layout_index + 1} of {state.level_config['layout_count']}.",
        game_state=state.to_dict(), log=[ai.start_event(state, "restart")])


@router.post("/move", response_model=GameResponse)
def move_player(payload: MoveRequest) -> GameResponse:
    state = _state(payload.game_id)
    ai.ensure_baseline(state)
    prev = (int(state.player["x"]), int(state.player["y"]), str(state.player["timeline"]))
    success, message, state, note = manager.move_player(payload.game_id, payload.direction)
    log = [ai.analyze_step(state, "move", payload.direction.strip().lower(), prev)] if success else []
    return GameResponse(success=success, message=message, notification=note, game_state=state.to_dict(), log=log)


@router.post("/move-to", response_model=GameResponse)
def move_player_to(payload: MoveToRequest) -> GameResponse:
    """Click-to-move: BFS finds the walking route, then the player walks it tile by tile."""
    state = _state(payload.game_id)
    ai.ensure_baseline(state)
    route = ai.walk_route(state, payload.x, payload.y) if state.status == "playing" else None
    log: List[dict] = []
    success, message, state, note = manager.move_player_to(
        payload.game_id, payload.x, payload.y, route,
        on_step=lambda kind, action, prev: log.append(ai.analyze_step(state, kind, action, prev)))
    return GameResponse(success=success, message=message, notification=note, game_state=state.to_dict(), log=log)


@router.post("/switch-timeline", response_model=GameResponse)
def switch_timeline(payload: SwitchTimelineRequest) -> GameResponse:
    state = _state(payload.game_id)
    ai.ensure_baseline(state)
    prev = (int(state.player["x"]), int(state.player["y"]), str(state.player["timeline"]))
    success, message, state, note = manager.switch_timeline(payload.game_id, payload.timeline)
    log = [ai.analyze_step(state, "switch", f"switch_to_{payload.timeline.strip().lower()}", prev)] if success else []
    return GameResponse(success=success, message=message, notification=note, game_state=state.to_dict(), log=log)


@router.post("/alternative-mode", response_model=AlternativeModeResponse)
def alternative_exploration_mode(payload: AlternativeModeRequest) -> AlternativeModeResponse:
    """Preview (confirm=false) or pay (confirm=true) the 20-25 move penalty that unlocks all timelines."""
    _state(payload.game_id)
    success, penalty, can_afford, message, state = manager.handle_alternative_mode(payload.game_id, payload.confirm)
    return AlternativeModeResponse(success=success, penalty=penalty, can_afford=can_afford,
                                   message=message, game_state=state.to_dict())


@router.post("/hint", response_model=HintResponse)
def request_hint(payload: HintRequest) -> HintResponse:
    """BFS, A* or DFS route to the next objective. Never costs a move."""
    state = _state(payload.game_id)
    if state.status != "playing":
        raise HTTPException(status_code=400, detail=f"Cannot calculate hint after game has ended ({state.status}).")
    try:
        return HintResponse(**ai.plan_hint(state, payload.algorithm))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/state/{game_id}", response_model=GameResponse)
def get_game_state(game_id: str) -> GameResponse:
    state = _state(game_id)
    return GameResponse(success=True, message="Current game state retrieved.", game_state=state.to_dict())


# --------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------
app = FastAPI(title="CHRONOSHIFT API", version="2.0.0",
              description="Game engine + BFS / A* / DFS search for CHRONOSHIFT.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    return FileResponse(FRONTEND_FILE)
