"""The HTTP and WebSocket API and the MCP stdio proxy."""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.tools import TOOLS
from tests.fixtures import ISLAND_PTS, mk_core as mk  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    from starlette.testclient import TestClient

    from ridgelifter.server import create_app

    eng = mk(tmp_path)
    app = create_app(eng)
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        c.eng = eng
        yield c


def test_api_tools_and_calls(client):
    assert client.get("/api/health").json()["ok"] is True
    cat = client.get("/api/tools").json()
    assert {t["name"] for t in cat} == set(TOOLS)
    r = client.post("/api/tool/list_layers", json={"args": {}})
    assert [x["name"] for x in r.json()] == ["Island", "Hill", "Mesa"]
    r = client.post("/api/tool/update_layer", json={"args": {"layer": "Hill", "changes": {"height_m": 111}}, "who": "user"})
    assert r.status_code == 200 and r.json()["changed"] is True
    assert client.eng.history[-1]["who"] == "user"
    r = client.post("/api/tool/update_layer", json={"args": {"layer": "Hill", "changes": {"op": "nope"}}})
    assert r.status_code == 400 and "is not one of the allowed values" in r.json()["error"]
    assert client.post("/api/tool/not_a_tool", json={}).status_code == 404
    r = client.post("/api/tool/render", json={"args": {"view": "hillshade", "size": 256}}).json()
    from PIL import Image

    im = Image.open(io.BytesIO(base64.b64decode(r["png_b64"])))
    assert im.size == (256, 256)
    assert client.get("/api/image/render.png").headers["content-type"] == "image/png"
    proj = client.get("/api/project").json()
    assert proj["project"]["layers"][1]["height_m"] == 111.0


def test_api_refuses_foreign_hosts_and_origins(client):
    r = client.get("/api/health", headers={"host": "evil.example.com"})
    assert r.status_code == 403
    r = client.get("/api/health", headers={"origin": "http://evil.example.com"})
    assert r.status_code == 403
    r = client.get("/api/health", headers={"origin": "http://localhost:5173"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_websocket_streams_edits_from_any_client(client):
    with client.websocket_connect("/ws", headers={"host": "127.0.0.1:8765"}) as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        client.post("/api/tool/update_layer", json={"args": {"layer": "Mesa", "changes": {"height_m": 222}, "reason": "from the agent"}, "who": "agent"})
        ev = ws.receive_json()
        assert ev["type"] == "edit" and ev["entry"]["who"] == "agent" and ev["entry"]["reason"] == "from the agent"
        client.post("/api/tool/status", json={"args": {"text": "looking at the mesa"}, "who": "agent"})
        ev = ws.receive_json()
        assert ev["type"] == "status" and ev["text"] == "looking at the mesa"


def test_websocket_refuses_a_foreign_origin(client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"host": "127.0.0.1:8765", "origin": "http://evil.example.com"}) as ws:
            ws.receive_json()


def test_mcp_stdio_end_to_end_starts_the_engine(tmp_path):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    env = dict(os.environ, RIDGELIFTER_ROOT=str(tmp_path), RIDGELIFTER_PORT=str(port))
    p = subprocess.Popen([sys.executable, str(REPO / "ridgelifter" / "mcp_server.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)

    def send(o):
        p.stdin.write((json.dumps(o) + "\n").encode())
        p.stdin.flush()

    def recv():
        line = p.stdout.readline()
        assert line, "the server closed stdout"
        return json.loads(line)  # raises if anything but protocol JSON was written to stdout

    engine_pid = None
    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})
        assert recv()["result"]["serverInfo"]["name"] == "RidgeLifter"
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        def call(i, name, args):
            send({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}})
            return recv()["result"]

        r = call(2, "project", {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 64.0, "name": "e2e"}})
        assert not r.get("isError"), r
        r = call(3, "add_layer", {"type": "island", "name": "I", "points": ISLAND_PTS, "space": "norm", "shape_kind": "spline"})
        assert not r.get("isError"), r
        r = call(4, "render", {"view": "hillshade", "size": 256})
        assert [c["type"] for c in r["content"]] == ["text", "image"]
        r = call(5, "add_layer", {"type": "zone", "name": "Z", "props": {"op": "bogus"}})
        assert r["isError"] and "is not one of the allowed values" in r["content"][0]["text"]
        r = call(6, "project", {"action": "open", "args": {"path": "/etc/passwd"}})
        assert r["isError"] and "outside the generator folder" in r["content"][0]["text"]
        import urllib.request

        health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5).read())
        assert health["project"] == "e2e"
    finally:
        try:
            import urllib.request

            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/tool/status", data=b"{}", method="POST")
        except Exception:  # noqa: BLE001
            pass
        p.stdin.close()
        p.terminate()
        # the engine was started detached: stop it so the test leaves nothing running
        try:
            out = subprocess.run(["pgrep", "-f", f"ridgelifter.py --port {port}"], capture_output=True, text=True).stdout.split()
            for pid in out:
                if int(pid) != os.getpid():
                    os.kill(int(pid), 15)
        except Exception:  # noqa: BLE001
            pass


def test_the_server_ships_the_working_method_and_two_prompts():
    from ridgelifter import agent_guidance as AG
    from ridgelifter.toolkit import TOOLS

    assert "How to work" in AG.INSTRUCTIONS and len(AG.INSTRUCTIONS) < 6000
    tools_named = [t for t in TOOLS.values() if t.public]
    for t in tools_named:  # every public tool is named in the line the agent reads first, or is one of the grouped ones
        assert t.name in AG.TOOLS_LINE, t.name
    src = (REPO / "ridgelifter" / "mcp_server.py").read_text()
    assert "INSTRUCTIONS" in src and "recreate_island_from_picture" in src and "act_on_my_markup" in src


def test_the_mcp_proxy_offers_every_public_tool_with_the_registrys_parameters(tmp_path):
    """v7.2 A12 (2.1 #5): the proxy is built from the registry, so a stale MCP surface means a process that was not restarted; this pins that a fresh one matches."""
    from ridgelifter.toolkit import TOOLS

    env = dict(os.environ, RIDGELIFTER_ROOT=str(tmp_path), RIDGELIFTER_PORT="1")
    p = subprocess.Popen([sys.executable, str(REPO / "ridgelifter" / "mcp_server.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    try:
        def send(o):
            p.stdin.write((json.dumps(o) + "\n").encode())
            p.stdin.flush()

        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})
        json.loads(p.stdout.readline())
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        listed = {t["name"]: t for t in json.loads(p.stdout.readline())["result"]["tools"]}
    finally:
        p.stdin.close()
        p.terminate()
    public = {n: s for n, s in TOOLS.items() if s.public}
    assert set(listed) == set(public)
    for name, spec in public.items():
        want = set(spec.signature.parameters) - {"eng"}
        have = set(listed[name]["inputSchema"].get("properties", {}))
        assert want <= have and have - want <= {"label", "page", "dry_run"} and "page" in have, (name, want ^ have)  # the proxy adds only the edit-group label and the reply page


def test_the_server_answers_while_a_tool_call_holds_the_engine(client):
    """Fix 2026-11-25: /api/project waited for engine.lock on the event loop, so one long tool call froze health, rasters and the WebSocket.
    Hold the lock in one thread, ask for the project in another, and the health check must still answer at once."""
    import threading
    import time

    held, release = threading.Event(), threading.Event()

    def hold():
        with client.eng.lock:
            held.set()
            release.wait(5)

    threading.Thread(target=hold, daemon=True).start()
    held.wait(2)
    waiter = threading.Thread(target=lambda: client.get("/api/project"), daemon=True)
    waiter.start()
    time.sleep(0.2)  # the project request is now waiting for the lock
    t0 = time.perf_counter()
    assert client.get("/api/health").json()["ok"] is True
    assert time.perf_counter() - t0 < 1.0
    release.set()
    waiter.join(5)


def test_no_async_route_waits_for_the_engine_lock_on_the_event_loop():
    """A structural guard for the same fault: inside an `async def` route, `engine.lock` may only be taken in a nested (thread) function."""
    import ast

    src = (REPO / "ridgelifter" / "server.py").read_text(encoding="utf-8")
    bad = []
    for fn in ast.walk(ast.parse(src)):
        if not isinstance(fn, ast.AsyncFunctionDef):
            continue
        todo = list(fn.body)
        while todo:
            n = todo.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue  # a nested function runs in a worker thread
            if isinstance(n, ast.With) and any("engine.lock" in ast.unparse(i.context_expr) for i in n.items):
                bad.append(fn.name)
            todo.extend(ast.iter_child_nodes(n))
    assert not bad, f"async routes taking engine.lock on the event loop: {bad}"
