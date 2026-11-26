"""Editor-only routes for the system file dialog (not tools: an agent cannot reach them, so it cannot grant itself files outside the generator folder).

    POST /api/pick     body {"mode": "open"|"save"|"folder", "kind": "project"|"mesh"|"any", "title": str, "name": str}  ->  {"path": str | null}
    GET  /api/recent   the last project files the person opened or saved: [{"path", "name"}]
    POST /api/recent   body {"path": str}: put a path (already granted) at the top of the list
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from ridgelifter.engine import Engine
from ridgelifter.file_dialog import pick
from ridgelifter.kernel import ModelError
from ridgelifter.model_consts import project_stem


def _name(p: str) -> str:
    n = Path(p).name
    return project_stem(n)


def routes_files(app: FastAPI, engine: Engine) -> None:
    @app.post("/api/pick")
    async def pick_file(request: Request):
        body = await request.json()
        mode, kind = str(body.get("mode", "open")), str(body.get("kind", "any"))
        start = engine.path.parent if engine.path else engine.root / "projects"
        try:
            path = await run_in_threadpool(pick, mode, str(body.get("title") or "Choose"), kind, str(start) if start.exists() else str(engine.root), str(body.get("name") or ""))
        except ModelError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        if path:
            engine.access.grant(path)
        return {"path": path}

    @app.get("/api/recent")
    async def recent():
        return [{"path": p, "name": _name(p)} for p in engine.access.recent() if Path(p).is_file()]

    @app.post("/api/recent")
    async def add_recent(request: Request):
        path = str((await request.json()).get("path", ""))
        if not path or not engine.access.ok(path):
            return JSONResponse({"error": "not a path the file dialog gave"}, status_code=400)
        engine.access.remember(path)
        return {"ok": True}
