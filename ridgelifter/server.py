"""The engine process: one process owns the document; the editor and the MCP server are clients.

FastAPI on 127.0.0.1 only.

    GET  /api/health            {ok, version, project}
    GET  /api/tools             every tool: name, kind, doc, parameter list
    POST /api/tool/{name}       body {"args": {...}, "who": "user"|"agent"}  ->  JSON result
                                 (image tools return {"image": true, "info": {...}, "png_b64": "..."})
    GET  /api/project           the whole document (JSON) + version
    GET  /api/image/{name}.png  the last image a tool produced (so a browser can show it)
    WS   /ws                    events: hello, edit, status, project, undo  (the live activity feed)

A browser page on another origin must not be able to drive the engine (DNS rebinding / drive-by):
every request's Host must be localhost / 127.0.0.1 and any Origin must be too.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import time
import traceback
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ridgelifter.engine import Engine
from ridgelifter.model import ModelError
from ridgelifter.dispatch import call_tool
from ridgelifter.toolkit import TOOLS, ImageResult
from ridgelifter import __version__, render as R, reference_ops, soaring_ops
from ridgelifter.log import log
from ridgelifter.preview import fine_state
from ridgelifter import tools  # noqa: F401  (importing it registers every tool)
from ridgelifter.server_files import routes_files
from core.views import HEIGHT_STOPS

LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}


def _host_ok(host_header: str | None) -> bool:
    if not host_header:
        return False
    h = host_header.strip().lower()
    if h.startswith("["):
        h = h.split("]")[0] + "]"
    else:
        h = h.split(":")[0]
    return h in LOCAL_HOSTS


def _origin_ok(origin: str | None) -> bool:
    if not origin:
        return True  # non-browser clients (the MCP proxy, curl) send none
    from urllib.parse import urlparse

    try:
        host = urlparse(origin).hostname or ""
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


def _clean(o: Any) -> Any:
    """Make a result JSON-safe: numpy scalars/arrays become numbers/lists, NaN and inf become null."""
    import math

    import numpy as np

    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, Path):
        return str(o)
    return o


def tool_catalogue() -> list[dict]:
    out = []
    for spec in TOOLS.values():
        params = []
        for p in spec.signature.parameters.values():
            params.append(
                {
                    "name": p.name,
                    "annotation": str(p.annotation) if p.annotation is not inspect.Parameter.empty else None,
                    "required": p.default is inspect.Parameter.empty,
                    "default": None if p.default is inspect.Parameter.empty else p.default,
                }
            )
        out.append({"name": spec.name, "kind": spec.kind, "public": spec.public, "doc": spec.doc, "params": params})
    return out


def _route_guard(app: FastAPI) -> None:
    """Localhost-only guard and CORS."""
    @app.middleware("http")
    async def guard(request: Request, call_next):
        if not _host_ok(request.headers.get("host")) or not _origin_ok(request.headers.get("origin")):
            return JSONResponse({"error": "refused: the engine only talks to localhost"}, status_code=403)
        if request.method == "OPTIONS":
            origin = request.headers.get("origin", "")
            return Response(status_code=204, headers={"Access-Control-Allow-Origin": origin, "Access-Control-Allow-Methods": "GET,POST,OPTIONS", "Access-Control-Allow-Headers": "content-type"})
        resp = await call_next(request)
        origin = request.headers.get("origin")
        if origin:
            resp.headers["Access-Control-Allow-Origin"] = origin
        return resp


def _routes_core(app: FastAPI, engine: Engine, started: float) -> None:
    """Health, tool catalogue, whole project."""
    @app.get("/api/health")
    async def health():
        return {"ok": True, "version": engine.version, "epoch": engine.epoch, "project": engine.project.meta.get("name"), "file": str(engine.path) if engine.path else None, "uptime_s": round(time.time() - started, 1)}

    @app.get("/api/tools")
    async def tools():
        return tool_catalogue()

    @app.get("/api/project")
    async def project():
        def work():
            with engine.lock:
                return {"version": engine.version, "epoch": engine.epoch, "path": str(engine.path) if engine.path else None, "unsaved": engine.unsaved, "project": engine.project.to_dict()}

        # in a worker thread: waiting for engine.lock on the event loop froze the whole server (health, rasters, the WebSocket) for as long as a tool call held it
        # (fix 2026-11-25: the editor's background did not load, and the MCP proxy, seeing no health reply, started a second engine)
        return await run_in_threadpool(work)


def _routes_tool_call(app: FastAPI, engine: Engine, ctx: "_Images") -> None:
    """The one POST route every tool call goes through."""
    @app.post("/api/tool/{name}")
    async def run_tool(name: str, request: Request):
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001 - a missing or malformed JSON body means "no arguments"
            body = {}
        args = dict(body.get("args") or {})
        if body.get("who"):
            args["_who"] = body["who"]
        if name not in TOOLS:
            return JSONResponse({"error": f"unknown tool {name!r}", "tools": sorted(TOOLS)}, status_code=404)
        try:
            res = await run_in_threadpool(call_tool, engine, name, args)
        except ModelError as e:
            return JSONResponse({"error": str(e), "kind": "refused"}, status_code=400)
        except (TypeError, ValueError, KeyError, IndexError) as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}", "kind": "bad_request", "trace": traceback.format_exc(limit=4)}, status_code=400)
        except Exception as e:  # noqa: BLE001
            trace = traceback.format_exc(limit=8)
            log.error("tool %s failed with an internal error: %s\n%s", name, e, trace)  # engine.log, so a report can point at it (v8 E7)
            return JSONResponse({"error": f"{type(e).__name__}: {e}", "kind": "internal", "trace": trace, "log": str(engine.workdir / "engine.log"), "version": __version__, "tool": name}, status_code=500)
        if isinstance(res, ImageResult):
            ctx.last[res.name] = res.png
            saved_path = None
            try:
                (ctx.dir / f"latest_{res.name}.png").write_bytes(res.png)
                # a file per call: a render the agent still needs is never overwritten; the last 50 are kept
                ctx.seq += 1
                saved = ctx.dir / f"{res.name}_v{engine.version}_{ctx.seq}.png"
                saved.write_bytes(res.png)
                saved_path = str(saved)
                old = sorted((f for f in ctx.dir.glob("*_v*_*.png")), key=lambda f: f.stat().st_mtime)
                for f in old[:-50]:
                    f.unlink(missing_ok=True)
            except OSError:
                pass
            return JSONResponse(_clean({"image": True, "name": res.name, "info": {**res.info, "saved_to": saved_path} if saved_path else res.info, "png_b64": base64.b64encode(res.png).decode("ascii"), "url": f"/api/image/{res.name}.png", "path": saved_path}))
        return JSONResponse(_clean(res))


def _routes_rasters(app: FastAPI, engine: Engine) -> None:
    """Map pictures the editor draws as its background."""
    @app.get("/api/raster")
    async def raster(view: str = "hillshade", size: int = 1024, debug: int = 0, z_factor: float = 2.0, contours_m: float | None = None,
                     x0: float | None = None, y0: float | None = None, x1: float | None = None, y1: float | None = None, final: int = 0, cell: float | None = None):
        """cell (v8 D3): the picture of a region from the whole map evaluated on a finer grid of about that cell size in metres (the first call evaluates it, a minute on a big map; later ones are crops); X-Cell-M says the cell size used, and a grid no finer than the editing one is the plain picture. The map as a plain picture for the editor's background: no outlines, labels or grid (the editor draws those itself,
        in the same world-metre coordinates). x0,y0,x1,y1 (world metres) crop to a region. The X-Image-Extent header says where the
        picture sits in world metres. final=1 shows the finished result (detail noise, erosion, lakes and rivers as water; the first call after an edit runs the finishing pass, a couple of seconds). debug=1 adds the engine's own vertex dots (used by the coordinate round-trip test)."""

        region = (x0, y0, x1, y1) if None not in (x0, y0, x1, y1) else None

        def work():
            st = fine_state(engine, cell) if cell and not final else None
            if st is not None:
                png, info = R.render_view(st["project"], st["ev"], view, region, size, False, False, False, None, z_factor, contours_m, None, None)
                info["cell_m"] = round(st["project"].world["metres_per_pixel"], 3)
                return png, info, engine.version
            ev = engine.evaluation()
            fin = engine.finished() if final else None
            png, info = R.render_view(engine.project, ev, view, region, size, bool(debug), bool(debug), False, None, z_factor, contours_m, None, fin)
            info["cell_m"] = round(engine.project.world["metres_per_pixel"], 3)
            return png, info, engine.version

        try:
            png, info, ver = await run_in_threadpool(work)
        except (ValueError, KeyError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return Response(png, media_type="image/png", headers={"X-Project-Version": str(ver), "X-Image-Extent": json.dumps(info["image_extent_m"]), "X-Cell-M": str(info["cell_m"]), "Cache-Control": "no-store", "Access-Control-Expose-Headers": "X-Project-Version, X-Image-Extent, X-Cell-M"})

    @app.get("/api/change.png")
    async def change_png():
        """Outline of the area the latest edit changed by more than 1 m in the composition, as an RGBA picture over the whole map.
        X-Change carries {version, extent_m, area_km2}. An edit that changed nothing returns 204."""
        png, info = await run_in_threadpool(engine.change_outline)
        hdr = {"X-Change": json.dumps(info), "Cache-Control": "no-store", "Access-Control-Expose-Headers": "X-Change"}
        if png is None:
            return Response(status_code=204, headers=hdr)
        return Response(png, media_type="image/png", headers=hdr)


def _routes_reference_and_soaring(app: FastAPI, engine: Engine) -> None:
    """Reference pictures and the flying-check overlay."""
    @app.post("/api/reference/upload")
    async def reference_upload(request: Request, name: str = "reference.png", layer: str | None = None):
        """Raw picture bytes in the body -> references/ and a new reference layer (or a new picture on `layer`). Same result as set_reference."""

        data = await request.body()
        try:
            res = await run_in_threadpool(reference_ops.store_upload, engine, data, name, layer)
        except ModelError as e:
            return JSONResponse({"error": str(e), "kind": "refused"}, status_code=400)
        return JSONResponse(_clean(res))

    @app.get("/api/reference/{ref}/image")
    async def reference_image(ref: str):
        """The reference's own picture file."""

        try:
            path = await run_in_threadpool(reference_ops.reference_file, engine, ref)
        except ModelError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        if not path.is_file():
            return JSONResponse({"error": "the picture file is missing"}, status_code=404)
        mt = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return Response(path.read_bytes(), media_type=mt, headers={"Cache-Control": "no-cache"})

    @app.get("/api/reference/{ref}/warp.png")
    async def reference_warp_png(ref: str, size: int = 1024, x0: float | None = None, y0: float | None = None, x1: float | None = None, y1: float | None = None):
        """The reference draped on the map as RGBA (alpha 0 where the picture does not cover); X-Image-Extent = where it sits, world metres."""

        region = (x0, y0, x1, y1) if None not in (x0, y0, x1, y1) else None
        try:
            png, reg, ver = await run_in_threadpool(reference_ops.warp_rgba, engine, ref, size, region)
        except ModelError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return Response(png, media_type="image/png", headers={"X-Project-Version": str(ver), "X-Image-Extent": json.dumps(reg), "Cache-Control": "no-store", "Access-Control-Expose-Headers": "X-Project-Version, X-Image-Extent"})

    @app.get("/api/soaring/overlay.png")
    async def soaring_overlay_png(dir: str = "W", size: int = 1024, x0: float | None = None, y0: float | None = None, x1: float | None = None, y1: float | None = None, final: int = 0):
        """The flying check for one wind direction as RGBA (green = soarable face, blue = lee, yellow = landing area, outlines = launch / landing places);
        X-Image-Extent = where it sits, world metres; X-Soaring (JSON) = that direction's numbers."""

        region = (x0, y0, x1, y1) if None not in (x0, y0, x1, y1) else None

        def work():
            name = soaring_ops._dir_name(dir)
            png, reg, res = soaring_ops.overlay_png(engine, name, size, None, bool(final), region)
            d = [x for x in res["directions"] if x["direction"] == name][0]
            return png, reg, d, engine.version

        try:
            png, reg, d, ver = await run_in_threadpool(work)
        except ModelError as e:
            return JSONResponse({"error": str(e), "kind": "refused"}, status_code=400)
        return Response(png, media_type="image/png", headers={"X-Project-Version": str(ver), "X-Image-Extent": json.dumps(reg), "X-Soaring": json.dumps(_clean(d)), "Cache-Control": "no-store", "Access-Control-Expose-Headers": "X-Project-Version, X-Image-Extent, X-Soaring"})


def _routes_heightfield(app: FastAPI, engine: Engine) -> None:
    """Raw terrain floats for the 3D view."""
    @app.get("/api/heightfield")
    async def heightfield(size: int = 513, final: int = 0, x0: float | None = None, y0: float | None = None, x1: float | None = None, y1: float | None = None, cell: float | None = None):
        """The terrain for the editor's 3D view as raw floats: n x n little-endian float32 GROUND heights (row 0 = the north edge) followed by n x n
        float32 WATER SURFACE heights (NaN where dry). Header X-Heightfield (JSON): n, extent_m, sea_level_m, min_m, max_m, final, version. n is at most the
        grid size. final=1: the finished result. x0,y0,x1,y1 (world metres) with cell (metres): a WINDOW of the whole map evaluated on a finer grid (v8 D3), a square cut of it; the header then also has window_m (the exact square, x0 y0 x1 y1) and cell_m."""
        import numpy as np
        from scipy import ndimage

        if size < 16:
            return JSONResponse({"error": "size must be at least 16"}, status_code=400)

        def window():
            st = fine_state(engine, cell)
            if st is None:
                raise ValueError("the editing grid is already that fine")
            p, ev = st["project"], st["ev"]
            g, w = ev.height, R.preview_water(p, ev)[1]
            res, mpp = g.shape[0], p.world["metres_per_pixel"]
            c0, c1 = int(round(x0 / mpp)), int(round(x1 / mpp)) + 1
            r0, r1 = int(round((p.extent_m - y1) / mpp)), int(round((p.extent_m - y0) / mpp)) + 1
            c0, r0 = max(c0, 0), max(r0, 0)
            side = max(2, min(min(c1, res) - c0, min(r1, res) - r0))
            gs, ws = g[r0:r0 + side, c0:c0 + side].astype("<f4"), w[r0:r0 + side, c0:c0 + side].astype("<f4")
            win = [c0 * mpp, p.extent_m - (r0 + side - 1) * mpp, (c0 + side - 1) * mpp, p.extent_m - r0 * mpp]
            meta = {"n": side, "extent_m": (side - 1) * mpp, "sea_level_m": p.world["sea_level_m"], "min_m": float(gs.min()), "max_m": float(gs.max()), "final": False, "version": engine.version, "ramp": [[a, list(b)] for a, b in HEIGHT_STOPS],
                    "window_m": [round(v, 2) for v in win], "cell_m": round(mpp, 3)}
            return meta, np.ascontiguousarray(gs).tobytes() + np.ascontiguousarray(ws).tobytes()

        def work():
            if cell and None not in (x0, y0, x1, y1) and not final:
                return window()
            ev = engine.evaluation()
            p = engine.project
            if final:
                fin = engine.finished()
                g, w = fin.height, fin.water_surface
            else:
                g, w = ev.height, R.preview_water(p, ev)[1]
            res = g.shape[0]
            n = int(min(size, res))
            if n == res:
                gs, ws = g.astype("<f4"), w.astype("<f4")
            else:
                pos = np.linspace(0, res - 1, n)
                rr, cc = np.meshgrid(pos, pos, indexing="ij")
                gs = ndimage.map_coordinates(g, [rr, cc], order=1).astype("<f4")
                idx = np.rint(pos).astype(int)
                ws = w[np.ix_(idx, idx)].astype("<f4")
            meta = {"n": n, "extent_m": p.extent_m, "sea_level_m": p.world["sea_level_m"], "min_m": float(gs.min()), "max_m": float(gs.max()), "final": bool(final), "version": engine.version, "ramp": [[a, list(b)] for a, b in HEIGHT_STOPS]}
            return meta, np.ascontiguousarray(gs).tobytes() + np.ascontiguousarray(ws).tobytes()

        try:
            meta, body = await run_in_threadpool(work)
        except (ValueError, KeyError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return Response(body, media_type="application/octet-stream", headers={"X-Heightfield": json.dumps(meta), "Cache-Control": "no-store", "Access-Control-Expose-Headers": "X-Heightfield"})


from ridgelifter.saved_view_ops import render_view as render_view_op


def _routes_saved_images(app: FastAPI, engine: Engine, ctx: "_Images") -> None:
    """Saved views, variant sheets, last rendered images."""
    @app.get("/api/view/{name}.png")
    async def view_image(name: str, size: int = 1024):
        """A saved view rendered as saved (extent / camera, picture, visible layers, overlays)."""
        try:
            res = await run_in_threadpool(render_view_op, engine, name, size)
        except ModelError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return Response(res.png, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/variants/{sid}.png")
    async def variant_sheet(sid: str):
        st = (getattr(engine, "variant_sets", None) or {}).get(sid)
        if st is None:
            return JSONResponse({"error": f"no variant set {sid!r}"}, status_code=404)
        return Response(st["sheet"], media_type="image/png")

    @app.get("/api/image/{name}.png")
    async def image(name: str):
        png = ctx.last.get(name)
        if png is None:
            p = ctx.dir / f"latest_{name}.png"
            if p.exists():
                png = p.read_bytes()
        if png is None:
            return JSONResponse({"error": f"no image named {name!r} yet"}, status_code=404)
        return Response(png, media_type="image/png")


def _route_events(app: FastAPI, engine: Engine) -> None:
    """Websocket carrying engine change events."""
    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        if not _host_ok(sock.headers.get("host")) or not _origin_ok(sock.headers.get("origin")):
            await sock.close(code=4403)
            return
        await sock.accept()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)

        def push(ev: dict) -> None:
            try:
                loop.call_soon_threadsafe(q.put_nowait, ev)
            except (RuntimeError, asyncio.QueueFull):
                pass

        unsub = engine.subscribe(push)

        async def reader() -> None:
            try:
                while True:
                    await sock.receive_text()  # clients may ping; edits only go through POST
            except (WebSocketDisconnect, RuntimeError):
                pass

        rt = asyncio.create_task(reader())
        try:
            await sock.send_json({"type": "hello", "version": engine.version, "epoch": engine.epoch, "project": engine.project.meta.get("name")})
            while not rt.done():
                try:
                    ev = await asyncio.wait_for(q.get(), 0.5)
                except asyncio.TimeoutError:
                    continue
                await sock.send_text(json.dumps(_clean(ev)))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            rt.cancel()
            unsub()


class _Images:
    """Where tool-call pictures are kept: in memory for the latest of each name, on disk for the last 50."""

    def __init__(self, img_dir: Path) -> None:
        self.dir = img_dir
        self.last: dict[str, bytes] = {}
        self.seq = 0


def create_app(engine: Engine, static_dir: str | Path | None = None, image_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="RidgeLifter v3 engine", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.engine = engine
    img_dir = Path(image_dir) if image_dir else engine.workdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ctx = _Images(img_dir)
    _route_guard(app)
    _routes_core(app, engine, time.time())
    _routes_tool_call(app, engine, ctx)
    _routes_rasters(app, engine)
    _routes_reference_and_soaring(app, engine)
    _routes_heightfield(app, engine)
    _routes_saved_images(app, engine, ctx)
    _route_events(app, engine)
    routes_files(app, engine)
    if static_dir and Path(static_dir).exists():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="editor")
    return app
