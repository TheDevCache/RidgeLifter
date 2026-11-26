"""RidgeLifter v3 MCP server: a THIN stdio client of the engine process.

It owns nothing. Every tool is generated from `ridgelifter.tools.TOOLS` (same names, parameters and
docstrings as the editor's own tool calls) and forwarded to the running engine over HTTP, so an
edit by the agent and an edit by the user go through exactly the same code and land in the same
document and the same activity feed. If the engine is not running this starts it.

Stdio hygiene (same hard rule as the v2 server): nothing may write to stdout except the protocol.
Run:  python ridgelifter/mcp_server.py        (no .bat: the desktop config points at python.exe)
Env:  RIDGELIFTER_ENGINE_URL (default http://127.0.0.1:8765), RIDGELIFTER_PORT
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import base64
import inspect
import json
import logging
import os
import subprocess
import time

import anyio
import anyio.to_thread
import httpx

from ridgelifter import tools  # noqa: F401  (importing it registers every tool and marks the public ones)
from ridgelifter.toolkit import TOOLS
from ridgelifter.mcp_args import proxy_params, to_send

from ridgelifter.paths import data_root, ensure_data_folder

ROOT = ensure_data_folder(data_root())
OUT_DIR = ROOT / "out" / "v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stderr), logging.FileHandler(OUT_DIR / "mcp.log", encoding="utf-8")],
)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("ridgelifter_mcp")

try:
    from mcp.server.fastmcp import FastMCP, Image
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"ridgelifter MCP needs the MCP Python SDK 1.x ('pip install \"mcp>=1.2,<2\"'): {exc}")

PORT = int(os.environ.get("RIDGELIFTER_PORT", "8765"))
BASE = os.environ.get("RIDGELIFTER_ENGINE_URL", f"http://127.0.0.1:{PORT}").rstrip("/")

from ridgelifter.agent_guidance import ACT_ON_MARKUP, EXPLAIN, INSTRUCTIONS, RECREATE_FROM_PICTURE

mcp = FastMCP("RidgeLifter", instructions=INSTRUCTIONS)
_client: httpx.Client | None = None


def client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(base_url=BASE, timeout=httpx.Timeout(600.0, connect=5.0), trust_env=False)
    return _client


def engine_up() -> bool:
    try:
        return client().get("/api/health", timeout=3.0).status_code == 200
    except httpx.HTTPError:
        return False


def _port_taken() -> bool:
    """Something already listens on the engine's port (a busy engine that is slow to answer /api/health)."""
    import socket
    from urllib.parse import urlparse

    u = urlparse(BASE)
    try:
        with socket.create_connection((u.hostname or "127.0.0.1", u.port or PORT), timeout=1.0):
            return True
    except OSError:
        return False


def start_engine() -> None:
    """Launch ridgelifter.py detached, then wait for /api/health. If the port is already taken the engine is running but busy: wait for it
    instead of starting a second one (which only fails to bind; engine.log showed it repeatedly before 2026-11-25)."""
    if _port_taken():
        log.info("engine at %s is not answering /api/health but its port is open; waiting for it", BASE)
        for _ in range(240):
            time.sleep(0.25)
            if engine_up():
                return
        raise RuntimeError(f"the engine at {BASE} holds its port but has not answered for 60 s; see {OUT_DIR / 'engine.log'}")
    log.info("engine not reachable at %s; starting it", BASE)
    logf = open(OUT_DIR / "engine.log", "ab")
    kw: dict = {"stdin": subprocess.DEVNULL, "stdout": logf, "stderr": logf, "cwd": str(_REPO)}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED | NEW_PROCESS_GROUP | NO_WINDOW
    else:
        kw["start_new_session"] = True
    cmd = [sys.executable, str(_REPO / "ridgelifter.py"), "--port", str(PORT), "--no-browser"]
    if ROOT != _REPO:
        cmd += ["--root", str(ROOT)]
    subprocess.Popen(cmd, **kw)
    for _ in range(120):
        time.sleep(0.25)
        if engine_up():
            log.info("engine is up")
            return
    raise RuntimeError(f"the engine did not start within 30 s; see {OUT_DIR / 'engine.log'}")


def call_engine(name: str, args: dict) -> dict:
    if not engine_up():
        start_engine()
    r = client().post(f"/api/tool/{name}", json={"args": args, "who": "agent"})
    try:
        data = r.json()
    except ValueError:
        raise RuntimeError(f"engine returned {r.status_code}: {r.text[:300]}")
    if r.status_code >= 400:
        msg = data.get("error", r.text)
        if data.get("kind") == "internal":
            log.error("engine internal error in %s: %s\n%s", name, msg, data.get("trace"))
        raise RuntimeError(msg)
    return data


def _j(o) -> str:
    return json.dumps(o, indent=2, default=str)


def _make(spec):
    params, doc = proxy_params(spec)  # the parameters the agent sees; `space` has no default (ridgelifter/mcp_args.py)

    async def proxy(**kwargs):
        t0 = time.time()
        data = await anyio.to_thread.run_sync(call_engine, spec.name, to_send(spec, kwargs))  # FastMCP fills in every default; send only what the agent gave (fix 2026-10-29)
        log.info("%s ok in %.2fs", spec.name, time.time() - t0)
        if isinstance(data, dict) and data.get("image") is True:
            png = base64.b64decode(data["png_b64"])
            saved = data.get("path") or str(OUT_DIR / "images" / f"latest_{data['name']}.png")
            info = {**(data.get("info") or {}), "saved_to": str(saved)}
            return [_j(info), Image(data=png, format="png")]
        return _j(data)

    # No return annotation on purpose: FastMCP would try to build a structured-output schema from it,
    # and an annotation such as `-> str` on a tool that returns image content breaks the call.
    proxy.__signature__ = inspect.Signature(params)  # type: ignore[attr-defined]
    proxy.__name__ = spec.name
    proxy.__doc__ = doc
    return proxy


def register() -> None:
    for spec in TOOLS.values():
        if not spec.public:
            continue  # internal names: the editor, the tests and replay call them, the agent does not see them (v6.2 R4)
        proxy = _make(spec)
        mcp.tool(name=spec.name, description=proxy.__doc__, structured_output=False)(proxy)


register()


@mcp.prompt(name="recreate_island_from_picture", description="Build an island that matches a picture, step by step")
def _prompt_recreate() -> str:
    return RECREATE_FROM_PICTURE


@mcp.prompt(name="act_on_my_markup", description="Read the notes and drawings left on the map and act on them")
def _prompt_markup() -> str:
    return ACT_ON_MARKUP


@mcp.prompt(name="explain_ridgelifter", description="Explain what RidgeLifter is and what it can do, in plain words")
def _prompt_explain() -> str:
    return EXPLAIN


def _isolate_stdout():
    sys.stdout.flush()
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(proto_fd, "wb")


def main() -> None:
    from io import TextIOWrapper

    from mcp.server.stdio import stdio_server

    proto = _isolate_stdout()
    log.info("RidgeLifter MCP proxy starting (python %s) -> %s", sys.version.split()[0], BASE)

    async def serve() -> None:
        out = anyio.wrap_file(TextIOWrapper(proto, encoding="utf-8"))
        async with stdio_server(stdout=out) as (read_stream, write_stream):
            await mcp._mcp_server.run(read_stream, write_stream, mcp._mcp_server.create_initialization_options())

    anyio.run(serve)


if __name__ == "__main__":
    main()
