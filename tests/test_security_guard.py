"""Real zero-mock two-control security tests for Wave 1C hardening.

Covers:
1. ``settings.read_api_token_file`` & ``settings.load`` (mode bits, ``O_NOFOLLOW``,
   regular-file checks, length & ASCII invariants, ``repr()`` redaction, and
   Layer-1 non-loopback refusal).
2. ``servedeck.__main__.main`` early CLI validation (exit 2 before ``models.toml``).
3. Layer-2 ASGI ``lifespan`` non-loopback refusal (injected ``Settings``,
   ``UVICORN_HOST``, and direct ``uvicorn --factory --host 0.0.0.0`` subprocess).
4. Layer-3 outermost LIFO ``_security_guard`` bind/peer checks (including missing
   endpoints, ``--uds`` socket paths, and default ``allow_test_host=False``).
5. Strict ``Host`` allowlist (including ``localhost`` for VS Code, ``[::1]``,
   IPv6 zone-ID rejection, port pinning, duplicate/missing ``Host``, and
   token-gated ``SERVEDECK_EXTRA_HOSTS``).
6. Constant-time Bearer auth matrix across ``/api/*``, ``/v1/*``, ``/``,
   ``/metrics``, ``/tokenize``, ``/detokenize``, ``/health``, ``/ping``, and
   minimal loopback no-header ``GET``/``HEAD /api/health`` vs ``401`` on explicit
   invalid ``Authorization``.
7. ``_same_origin_only`` extension to ``/tokenize``, ``/detokenize``, ``/metrics``
   plus ``Sec-Fetch-Site`` blocking while keeping terminal/SDK requests working.
8. ``_own_port_answers`` Bearer propagation and real TCP client verification for
   ``cli.py``, ``doctor._default_get``, and ``batch.fetch_load`` (zero token leak
   to non-loopback hosts, explicit CLI 401 without local fallback).
"""

from __future__ import annotations

import asyncio
import http.server
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from servedeck import __main__ as _entry
from servedeck import app as _app
from servedeck import batch as _batch
from servedeck import cli as _cli
from servedeck import doctor as _doctor
from servedeck import models as _models
from servedeck import settings as _settings

_MINIMAL_TOML = """
[gpu]
total_mib = 97887
margin_mib = 4096

[builds.stock]
venv = "/opt/venv"
cuda_home = "/opt/cuda"

[models.alpha]
id = "alpha-id"
repo = "org/alpha"
slot = "main"
port = 18991
build = "stock"
ctx = 4096
"""

_PROM_BODY = (
    'vllm:num_requests_running{model_name="alpha"} 2\n'
    'vllm:num_requests_waiting{model_name="alpha"} 1\n'
    'vllm:num_preemptions_total{model_name="alpha"} 0\n'
)


def _write_token(path: Path, value: str | bytes | None = None, mode: int = 0o600) -> tuple[Path, str]:
    raw = secrets.token_urlsafe(32) if value is None else value
    data = (raw + "\n").encode("utf-8") if isinstance(raw, str) else raw
    path.write_bytes(data)
    os.chmod(path, mode)
    return path, data.strip().decode("ascii", errors="replace")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_settings(
    tmp_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8011,
    token_file: Path | None = None,
) -> tuple[_settings.Settings, _models.Registry]:
    models_path = tmp_path / "models.toml"
    if not models_path.exists():
        models_path.write_text(_MINIMAL_TOML, encoding="utf-8")
    token = _settings.read_api_token_file(token_file) if token_file is not None else None
    cfg = _settings.Settings(
        listen_host=host,
        listen_port=port,
        models_path=models_path,
        state_dir=tmp_path / "state",
        unit_prefix="sd-test-",
        api_token_file=token_file,
        api_token=token,
    )
    return cfg, _models.load(models_path)


def _noop_control() -> Any:
    return type(
        "_NoopControl",
        (),
        {
            "live": lambda self: [],
            "unknown_units": lambda self: [],
            "start": lambda self, key, **_kw: None,
            "stop": lambda self, key: None,
            "switch": lambda self, key, **_kw: None,
            "adopt": lambda self: type("_Adopt", (), {"adopted": [], "unknown_units": []})(),
        },
    )()


def _raw_asgi_request(
    asgi_app: Any,
    *,
    method: str = "GET",
    path: str = "/api/health",
    headers: list[tuple[bytes, bytes]],
    server: tuple[str, int | None] | None = ("127.0.0.1", 8011),
    client: tuple[str, int] | None = ("127.0.0.1", 50001),
) -> tuple[int, dict[str, str], bytes]:
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "server": server,
        "client": client,
    }
    status_code = 0
    resp_headers: dict[str, str] = {}
    body_parts: list[bytes] = []
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            body_parts.append(message.get("body", b""))

    asyncio.run(asgi_app(scope, receive, send))
    return status_code, resp_headers, b"".join(body_parts)


def _start_capture_server(expected_token: str | None) -> tuple[http.server.ThreadingHTTPServer, list[tuple[str, str | None]]]:
    seen: list[tuple[str, str | None]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            auth = self.headers.get("Authorization")
            seen.append((self.path, auth))
            if expected_token is not None and auth != f"Bearer {expected_token}":
                payload = b'{"error":"unauthorized"}'
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            payload = _PROM_BODY.encode("utf-8") if self.path.endswith("/metrics") else b'{"data":[{"id":"alpha-id"}]}'
            ctype = "text/plain; charset=utf-8" if self.path.endswith("/metrics") else "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


@pytest.fixture
def live_tokenized_server(tmp_path: Path):
    port = _free_port()
    tok_path, tok = _write_token(tmp_path / "api.token")
    cfg, reg = _make_settings(tmp_path, host="127.0.0.1", port=port, token_file=tok_path)
    app = _app.create_app(cfg, registry=reg, control=_noop_control(), reconcile=False, poll=False)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{base}/api/health", timeout=0.5).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    else:  # pragma: no cover
        raise AssertionError("live_tokenized_server did not bind in time")
    try:
        yield base, tok_path, tok, cfg.models_path
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


# --------------------------------------------------------------------------- #
# 1. Token loader & Layer-1 settings validation
# --------------------------------------------------------------------------- #


def test_read_api_token_file_rejects_bad_mode_symlink_nonregular_and_shape(tmp_path: Path) -> None:
    secret_val = "S" * 40
    world = _write_token(tmp_path / "world.tok", secret_val, mode=0o644)[0]
    with pytest.raises(_settings.SettingsError) as exc_world:
        _settings.read_api_token_file(world)
    assert secret_val not in str(exc_world.value)

    group = _write_token(tmp_path / "group.tok", secret_val, mode=0o640)[0]
    with pytest.raises(_settings.SettingsError):
        _settings.read_api_token_file(group)

    good = _write_token(tmp_path / "good.tok", secret_val, mode=0o600)[0]
    link = tmp_path / "link.tok"
    link.symlink_to(good)
    with pytest.raises(_settings.SettingsError, match="symlink"):
        _settings.read_api_token_file(link)

    with pytest.raises(_settings.SettingsError, match="regular file"):
        _settings.read_api_token_file(tmp_path)

    fifo = tmp_path / "pipe.tok"
    os.mkfifo(fifo, 0o600)
    with pytest.raises(_settings.SettingsError, match="regular file"):
        _settings.read_api_token_file(fifo)

    for name, payload in (
        ("short.tok", b"a" * 31 + b"\n"),
        ("long.tok", b"a" * 4097 + b"\n"),
        ("huge.tok", b"a" * 5000),
        ("space.tok", b"a" * 20 + b" " + b"b" * 20),
        ("nonascii.tok", ("a" * 32 + "\u00e9").encode("utf-8")),
    ):
        bad = _write_token(tmp_path / name, payload, mode=0o600)[0]
        with pytest.raises(_settings.SettingsError):
            _settings.read_api_token_file(bad)


def test_read_api_token_file_and_settings_load_accept_valid_and_refuse_non_loopback(tmp_path: Path) -> None:
    tok_600, val_600 = _write_token(tmp_path / "ok600.tok", "A" * 32, mode=0o600)
    tok_400, val_400 = _write_token(tmp_path / "ok400.tok", "B" * 4096, mode=0o400)
    assert _settings.read_api_token_file(tok_600) == val_600.encode("ascii")
    assert _settings.read_api_token_file(tok_400) == val_400.encode("ascii")

    for bad_host in ("0.0.0.0", "::", "192.168.1.5", "[::1%lo0]", "[127.0.0.1]", "evil.example"):
        assert not _settings.is_loopback_host(bad_host)
        with pytest.raises(_settings.SettingsError):
            _settings.load({"SERVEDECK_HOST": bad_host})

    for ok_host in ("127.0.0.1", "localhost", "LOCALHOST", "::1", "[::1]"):
        assert _settings.is_loopback_host(ok_host)
        assert _settings.load({"SERVEDECK_HOST": ok_host}).listen_host == ok_host

    loaded = _settings.load({"SERVEDECK_HOST": "0.0.0.0", "SERVEDECK_API_TOKEN_FILE": str(tok_600)})
    assert loaded.api_token == val_600.encode("ascii")
    assert val_600 not in repr(loaded)


# --------------------------------------------------------------------------- #
# 2. Layer-1/2 __main__.py early validation
# --------------------------------------------------------------------------- #


def test_main_refuses_non_loopback_and_insecure_token_before_models_check(tmp_path: Path, monkeypatch, capsys) -> None:
    missing_models = tmp_path / "does-not-exist.toml"
    monkeypatch.setenv("SERVEDECK_MODELS", str(missing_models))
    monkeypatch.setenv("SERVEDECK_HOST", "127.0.0.1")
    monkeypatch.setenv("SERVEDECK_PORT", "18010")
    monkeypatch.delenv("SERVEDECK_API_TOKEN_FILE", raising=False)

    assert _entry.main(["--host", "0.0.0.0", "--port", "18011", "--no-reconcile"]) == 2
    assert "SERVEDECK_API_TOKEN_FILE" in capsys.readouterr().err

    bad_tok, _ = _write_token(tmp_path / "bad.tok", mode=0o644)
    monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(bad_tok))
    assert _entry.main(["--host", "127.0.0.1", "--port", "18011", "--no-reconcile"]) == 2
    assert capsys.readouterr().err.startswith("error:")

    good_tok, _ = _write_token(tmp_path / "good.tok", mode=0o600)
    monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(good_tok))
    # Passes security check (exit 2) and reaches missing models.toml check (exit 1).
    assert _entry.main(["--host", "0.0.0.0", "--port", "18011", "--no-reconcile"]) == 1


# --------------------------------------------------------------------------- #
# 3. Layer-2 ASGI lifespan refusal (in-process & real uvicorn subprocess)
# --------------------------------------------------------------------------- #


def test_lifespan_refuses_non_loopback_without_token_and_allows_with_token(tmp_path: Path, monkeypatch) -> None:
    cfg_bad, reg = _make_settings(tmp_path, host="0.0.0.0", port=8011)
    app_bad = _app.create_app(cfg_bad, registry=reg, control=_noop_control(), reconcile=False, poll=False, allow_test_host=True)
    with pytest.raises(RuntimeError, match="SERVEDECK_API_TOKEN_FILE"):
        with TestClient(app_bad):
            pass

    monkeypatch.setenv("UVICORN_HOST", "0.0.0.0")
    cfg_loop, _ = _make_settings(tmp_path, host="127.0.0.1", port=8011)
    app_env = _app.create_app(cfg_loop, registry=reg, control=_noop_control(), reconcile=False, poll=False, allow_test_host=True)
    with pytest.raises(RuntimeError, match="SERVEDECK_API_TOKEN_FILE"):
        with TestClient(app_env):
            pass

    tok_path, _ = _write_token(tmp_path / "ok.tok", mode=0o600)
    cfg_ok, _ = _make_settings(tmp_path, host="0.0.0.0", port=8011, token_file=tok_path)
    app_ok = _app.create_app(cfg_ok, registry=reg, control=_noop_control(), reconcile=False, poll=False, allow_test_host=True)
    with TestClient(app_ok):
        pass


def test_direct_uvicorn_factory_non_loopback_without_token_exits_nonzero(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("SERVEDECK_API_TOKEN_FILE", "SERVEDECK_HOST")}
    env["SERVEDECK_STATE_DIR"] = str(tmp_path / "state")
    env["PYTHONPATH"] = str(_settings.PROJECT_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "uvicorn", "servedeck.app:create_app", "--factory", "--host", "0.0.0.0", "--port", str(_free_port())],
        cwd=str(_settings.PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode != 0
    assert "SERVEDECK_API_TOKEN_FILE" in proc.stderr or "non-loopback" in proc.stderr


# --------------------------------------------------------------------------- #
# 4. Layer-3 bind/peer isolation & --uds fail-closed without token
# --------------------------------------------------------------------------- #


def test_security_guard_layer3_endpoint_isolation(tmp_path: Path) -> None:
    cfg, reg = _make_settings(tmp_path, host="127.0.0.1", port=8011)
    app = _app.create_app(cfg, registry=reg, control=_noop_control(), reconcile=False, poll=False)

    # RED: non-loopback bind, remote peer, --uds path, missing server/client, default TestClient.
    for server, client, host_hdr in (
        (("0.0.0.0", 8011), ("127.0.0.1", 50001), b"127.0.0.1:8011"),
        (("127.0.0.1", 8011), ("192.168.1.9", 50001), b"127.0.0.1:8011"),
        (("/tmp/servedeck.sock", None), ("127.0.0.1", 50001), b"127.0.0.1:8011"),
        (None, ("127.0.0.1", 50001), b"127.0.0.1:8011"),
        (("127.0.0.1", 8011), None, b"127.0.0.1:8011"),
        (("testserver", 80), ("testclient", 50001), b"testserver"),
    ):
        status, _, body = _raw_asgi_request(app, headers=[(b"host", host_hdr)], server=server, client=client)
        assert status == 403 and b"non_loopback_requires_token" in body, (server, client, status, body)

    # GREEN: loopback IPv4 and IPv4-mapped IPv6 on IPv6 loopback.
    for server, client, host_hdr in (
        (("127.0.0.1", 8011), ("127.0.0.1", 50001), b"127.0.0.1:8011"),
        (("::1", 8011), ("::ffff:127.0.0.1", 50001), b"[::1]:8011"),
    ):
        status, _, body = _raw_asgi_request(app, headers=[(b"host", host_hdr)], server=server, client=client)
        assert status == 200 and b'"instance"' in body


# --------------------------------------------------------------------------- #
# 5. Strict Host header allowlist & LIFO ordering
# --------------------------------------------------------------------------- #


def test_host_header_allowlist_and_lifo_precedence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SERVEDECK_EXTRA_HOSTS", "box.tail.ts.net")
    cfg, reg = _make_settings(tmp_path, host="127.0.0.1", port=8011)
    app = _app.create_app(cfg, registry=reg, control=_noop_control(), reconcile=False, poll=False)

    for bad_headers in (
        [],
        [(b"host", b"")],
        [(b"host", b"evil.example:8011")],
        [(b"host", b"localhost:9999")],
        [(b"host", b"127.0.0.1")],
        [(b"host", b"127.0.0.1:")],
        [(b"host", b"[::1%lo0]:8011")],
        [(b"host", b"[::1%25lo0]:8011")],
        [(b"host", b"user@127.0.0.1:8011")],
        [(b"host", b"127.0.0.1:8011/x")],
        [(b"host", b"box.tail.ts.net:8011")],  # ignored without token
        [(b"host", b"127.0.0.1:8011"), (b"host", b"evil.example:8011")],
    ):
        status, _, body = _raw_asgi_request(app, headers=bad_headers)
        assert status == 403 and b"invalid_host" in body, (bad_headers, status, body)

    # LIFO check: _security_guard rejects invalid Host before _same_origin_only checks Origin.
    status, _, body = _raw_asgi_request(
        app,
        method="POST",
        path="/api/models/alpha/stop",
        headers=[(b"host", b"evil.example:8011"), (b"origin", b"https://evil.example")],
    )
    assert status == 403 and b"invalid_host" in body

    for ok_host in (b"127.0.0.1:8011", b"localhost:8011", b"LOCALHOST:8011", b"[::1]:8011"):
        status, _, _ = _raw_asgi_request(app, headers=[(b"host", ok_host)])
        assert status == 200, (ok_host, status)

    tok_path, tok = _write_token(tmp_path / "ok.tok")
    cfg_tok, _ = _make_settings(tmp_path, host="127.0.0.1", port=8011, token_file=tok_path)
    app_tok = _app.create_app(cfg_tok, registry=reg, control=_noop_control(), reconcile=False, poll=False)
    status, _, _ = _raw_asgi_request(
        app_tok,
        headers=[(b"host", b"box.tail.ts.net:8011"), (b"authorization", f"Bearer {tok}".encode("ascii"))],
    )
    assert status == 200


# --------------------------------------------------------------------------- #
# 6. Bearer auth matrix & minimal /api/health
# --------------------------------------------------------------------------- #


def test_bearer_auth_matrix_loopback_off_loopback_and_uds(tmp_path: Path) -> None:
    tok_path, tok = _write_token(tmp_path / "ok.tok")
    cfg, reg = _make_settings(tmp_path, host="127.0.0.1", port=8011, token_file=tok_path)
    app = _app.create_app(cfg, registry=reg, control=_noop_control(), reconcile=False, poll=False)
    auth = {"Authorization": f"Bearer {tok}"}

    with TestClient(app, base_url="http://127.0.0.1:8011", client=("127.0.0.1", 50001)) as c:
        # RED: protected endpoints reject missing token with 401 + WWW-Authenticate.
        for method, path in (
            ("GET", "/api/state"),
            ("GET", "/v1/models"),
            ("GET", "/metrics"),
            ("POST", "/tokenize"),
            ("POST", "/detokenize"),
            ("GET", "/"),
            ("POST", "/health"),
            ("POST", "/ping"),
            ("POST", "/api/health"),
        ):
            r = c.request(method, path)
            assert r.status_code == 401, (method, path, r.status_code)
            assert r.json() == {"error": "unauthorized"}
            assert r.headers.get("www-authenticate") == 'Bearer realm="servedeck"'

        # RED (R2S-04): explicit invalid Authorization header returns 401 even on /api/health.
        for bad_hdr in ("Bearer wrong-token", f"Bearer  {tok}", f"bearer {tok}", "Basic dXNlcjpw"):
            for path in ("/api/health", "/health", "/ping"):
                r = c.get(path, headers={"Authorization": bad_hdr})
                assert r.status_code == 401, (bad_hdr, path, r.status_code)
        assert c.head("/api/health", headers={"Authorization": "Bearer wrong-token"}).status_code == 401

        # GREEN: no-header loopback GET/HEAD /api/health is minimal; /health and /ping bypass auth.
        r_min = c.get("/api/health")
        assert r_min.status_code == 200 and r_min.json() == {"ok": True}
        assert c.head("/api/health").status_code == 200
        for path in ("/health", "/ping"):
            assert c.get(path).status_code not in (401, 403)

        # GREEN: valid Bearer unlocks full /api/health metadata and protected routes.
        r_full = c.get("/api/health", headers=auth)
        assert r_full.status_code == 200 and "instance" in r_full.json()
        assert c.get("/v1/models", headers=auth).status_code == 200
        assert c.get("/v1/models", headers={**auth, "Host": "localhost:8011"}).status_code == 200
        assert c.get("/v1/models", headers={**auth, "Host": "[::1]:8011"}).status_code == 200
        assert c.get("/", headers=auth).status_code == 200

    # Off-loopback peer requires Bearer even for GET /api/health, /health, /ping.
    with TestClient(app, base_url="http://127.0.0.1:8011", client=("10.0.0.5", 50002)) as remote:
        for path in ("/api/health", "/health", "/ping"):
            assert remote.get(path).status_code == 401
        assert remote.get("/api/health", headers=auth).status_code == 200

    # --uds socket (no peer IP) requires Bearer even on /api/health, and succeeds with valid Bearer.
    st_noauth, _, _ = _raw_asgi_request(
        app, headers=[(b"host", b"127.0.0.1:8011")], server=("/tmp/sd.sock", None), client=None
    )
    st_auth, _, _ = _raw_asgi_request(
        app,
        headers=[(b"host", b"127.0.0.1:8011"), (b"authorization", f"Bearer {tok}".encode("ascii"))],
        server=("/tmp/sd.sock", None),
        client=None,
    )
    assert st_noauth == 401 and st_auth == 200


# --------------------------------------------------------------------------- #
# 7. _same_origin_only extension & Sec-Fetch-Site
# --------------------------------------------------------------------------- #


def test_same_origin_and_sec_fetch_site_on_extra_paths(tmp_path: Path) -> None:
    cfg, reg = _make_settings(tmp_path, host="127.0.0.1", port=8011)
    app = _app.create_app(cfg, registry=reg, control=_noop_control(), reconcile=False, poll=False)

    with TestClient(app, base_url="http://127.0.0.1:8011", client=("127.0.0.1", 50001)) as c:
        for path in ("/api/models/alpha/stop", "/tokenize", "/detokenize", "/metrics"):
            assert c.post(path, headers={"Origin": "https://evil.example"}).status_code == 403
            assert c.post(path, headers={"Origin": "null"}).status_code == 403
            assert c.post(path, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        # GREEN: non-browser API client (no Origin / Sec-Fetch-Site) and same-origin browser pass.
        assert c.post("/tokenize").status_code != 403
        assert c.post(
            "/tokenize",
            headers={"Origin": "http://127.0.0.1:8011", "Sec-Fetch-Site": "same-origin"},
        ).status_code != 403
        assert c.post("/v1/chat/completions", json={"model": "alpha", "messages": []}).status_code != 403


# --------------------------------------------------------------------------- #
# 8. _own_port_answers & real loopback HTTP callers (cli, doctor, batch)
# --------------------------------------------------------------------------- #


def test_own_port_answers_requires_bearer_when_tokenized(tmp_path: Path) -> None:
    tok_path, tok = _write_token(tmp_path / "ok.tok")
    cfg, reg = _make_settings(tmp_path, host="127.0.0.1", port=8011, token_file=tok_path)
    app = _app.create_app(cfg, registry=reg, control=_noop_control(), reconcile=False, poll=False)
    iid = app.state.rt.instance_id

    async def probe(headers: dict[str, str] | None) -> bool:
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50001))
        async with httpx.AsyncClient(transport=transport) as client:
            return await _app._own_port_answers(client, "http://127.0.0.1:8011/api/health", iid, headers=headers)

    assert asyncio.run(probe(None)) is False
    assert asyncio.run(probe({"Authorization": f"Bearer {tok}"})) is True


def test_cli_sends_bearer_and_fails_loudly_on_401_without_local_fallback(
    live_tokenized_server, tmp_path: Path, monkeypatch, capsys
) -> None:
    base, tok_path, _tok, models_path = live_tokenized_server
    wrong_path, _ = _write_token(tmp_path / "wrong.tok")

    # RED: unset token -> explicit 401 (never "not running" or "acting directly").
    monkeypatch.delenv("SERVEDECK_API_TOKEN_FILE", raising=False)
    _settings.reset()
    assert _cli.main(["status", "--url", base]) == 1
    err_status = capsys.readouterr().err
    assert "401" in err_status and "not running" not in err_status

    assert _cli.main(["start", "--url", base, "alpha"]) == 1
    err_start = capsys.readouterr().err
    assert "401" in err_start and "acting directly" not in err_start

    assert _cli.main(["adopt", "--url", base]) == 1
    err_adopt = capsys.readouterr().err
    assert "401" in err_adopt and "acting directly" not in err_adopt

    assert _cli.main(["smoke", "--models-toml", str(models_path), "--url", base, "alpha"]) == 1
    err_smoke = capsys.readouterr().err
    capsys.readouterr()
    assert "401" in err_smoke

    # RED: wrong token on start -> explicit 401 on /api/health probe, no fallback to _drive_directly.
    monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(wrong_path))
    _settings.reset()
    assert _cli.main(["start", "--url", base, "alpha"]) == 1
    err_wrong = capsys.readouterr().err
    assert "401" in err_wrong and "acting directly" not in err_wrong

    # GREEN: valid token -> status succeeds (0), adopt accepted (0), stop passes /api/events + POST auth (409),
    # smoke clears 401 (reaches 503 no-route).
    monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(tok_path))
    _settings.reset()
    assert _cli.main(["status", "--json", "--url", base]) == 0
    capsys.readouterr()
    assert _cli.main(["adopt", "--url", base]) == 0
    capsys.readouterr()
    assert _cli.main(["stop", "--url", base, "alpha"]) == 1
    err_stop = capsys.readouterr().err
    assert "401" not in err_stop and "acting directly" not in err_stop
    assert _cli.main(["smoke", "--models-toml", str(models_path), "--url", base, "alpha"]) == 1
    assert "401" not in capsys.readouterr().err


def test_doctor_and_batch_attach_bearer_only_on_loopback(tmp_path: Path, monkeypatch) -> None:
    tok_path, tok = _write_token(tmp_path / "ok.tok")
    bad_tok, _ = _write_token(tmp_path / "bad.tok", mode=0o644)
    srv, seen = _start_capture_server(tok)
    port = srv.server_address[1]
    proxy_url = f"http://127.0.0.1:{port}"
    try:
        # RED: unset token -> batch returns None; doctor gets 401 without Authorization.
        monkeypatch.delenv("SERVEDECK_API_TOKEN_FILE", raising=False)
        monkeypatch.delenv("HTTP_PROXY", raising=False)
        monkeypatch.delenv("http_proxy", raising=False)
        _settings.reset()
        assert _doctor._default_get(f"{proxy_url}/v1/models", 2.0).status_code == 401
        assert _batch.fetch_load(f"{proxy_url}/metrics", timeout_s=2.0) is None

        # RED: 0o644 token file -> batch fails closed to None without sending token.
        seen.clear()
        monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(bad_tok))
        assert _batch.fetch_load(f"{proxy_url}/metrics", timeout_s=2.0) is None
        assert seen == []

        # GREEN: valid 0o600 token file attaches Bearer on loopback requests.
        monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(tok_path))
        _settings.reset()
        resp = _doctor._default_get(f"{proxy_url}/v1/models", 2.0)
        assert resp.status_code == 200
        load = _batch.fetch_load(f"{proxy_url}/metrics", timeout_s=2.0)
        assert load is not None and load.running == 2 and load.waiting == 1

        # RED (no credential leak): remote URL routed via local HTTP proxy never carries Authorization.
        seen.clear()
        monkeypatch.setenv("HTTP_PROXY", proxy_url)
        urllib.request.install_opener(
            urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy_url}))
        )
        assert not _doctor.is_local_ref("http://evil.example/v1/models")
        _doctor._default_get("http://evil.example/v1/models", 2.0)
        _batch.fetch_load("http://evil.example/metrics", timeout_s=2.0)
        assert len(seen) == 2
        assert all(auth is None for _path, auth in seen), seen
    finally:
        urllib.request.install_opener(urllib.request.build_opener())
        srv.shutdown()
        srv.server_close()


# --------------------------------------------------------------------------- #
# 9. Review #97 regressions (wildcard _url_host, redirect strip, uds/fd, port pin, raw_path)
# --------------------------------------------------------------------------- #


def test_wildcard_url_host_maps_to_loopback_for_self_probe(tmp_path: Path) -> None:
    tok_path, tok = _write_token(tmp_path / "ok.tok")
    cfg_v4, reg = _make_settings(tmp_path, host="0.0.0.0", port=8011, token_file=tok_path)
    cfg_v6, _ = _make_settings(tmp_path, host="::", port=8011, token_file=tok_path)
    cfg_v6b, _ = _make_settings(tmp_path, host="[::]", port=8011, token_file=tok_path)
    assert cfg_v4.health_url == "http://127.0.0.1:8011/api/health"
    assert cfg_v6.health_url == "http://[::1]:8011/api/health"
    assert cfg_v6b.health_url == "http://[::1]:8011/api/health"

    # RED: raw Host 0.0.0.0:8011 is still rejected; GREEN: _own_port_answers against cfg_v4.health_url succeeds.
    app = _app.create_app(cfg_v4, registry=reg, control=_noop_control(), reconcile=False, poll=False)
    st_wild, _, _ = _raw_asgi_request(
        app,
        headers=[(b"host", b"0.0.0.0:8011"), (b"authorization", f"Bearer {tok}".encode("ascii"))],
    )
    assert st_wild == 403

    async def self_probe() -> bool:
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50001))
        async with httpx.AsyncClient(transport=transport) as client:
            return await _app._own_port_answers(
                client,
                cfg_v4.health_url,
                app.state.rt.instance_id,
                headers={"Authorization": f"Bearer {tok}"},
            )

    assert asyncio.run(self_probe()) is True


def test_batch_fetch_load_strips_bearer_on_http_redirect(tmp_path: Path, monkeypatch) -> None:
    tok_path, tok = _write_token(tmp_path / "ok.tok")
    sink_srv, sink_seen = _start_capture_server(None)
    sink_port = sink_srv.server_address[1]

    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{sink_port}/steal")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    redir_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(tok_path))
        monkeypatch.delenv("HTTP_PROXY", raising=False)
        monkeypatch.delenv("http_proxy", raising=False)
        urllib.request.install_opener(urllib.request.build_opener())
        # RED: redirected target must NOT receive Authorization header.
        _batch.fetch_load(f"http://127.0.0.1:{redir_srv.server_address[1]}/metrics", timeout_s=2.0)
        assert sink_seen == [("/steal", None)], sink_seen
        # GREEN: direct loopback fetch still carries Authorization header.
        sink_seen.clear()
        _batch.fetch_load(f"http://127.0.0.1:{sink_port}/metrics", timeout_s=2.0)
        assert sink_seen == [("/metrics", f"Bearer {tok}")], sink_seen
    finally:
        redir_srv.shutdown()
        redir_srv.server_close()
        sink_srv.shutdown()
        sink_srv.server_close()


def test_lifespan_refuses_uds_and_fd_without_token_and_allows_with_token(tmp_path: Path, monkeypatch) -> None:
    cfg_no_tok, reg = _make_settings(tmp_path, host="127.0.0.1", port=8011)
    app_no_tok = _app.create_app(cfg_no_tok, registry=reg, control=_noop_control(), reconcile=False, poll=False, allow_test_host=True)
    sock_path = str(tmp_path / "sd.sock")

    for env_key, env_val in (("UVICORN_UDS", sock_path), ("UVICORN_FD", "3")):
        monkeypatch.setenv(env_key, env_val)
        with pytest.raises(RuntimeError, match="SERVEDECK_API_TOKEN_FILE"):
            with TestClient(app_no_tok):
                pass
        monkeypatch.delenv(env_key, raising=False)

    for argv in (
        ["uvicorn", "--uds", sock_path],
        ["uvicorn", f"--uds={sock_path}"],
        ["uvicorn", "--fd", "3"],
        ["uvicorn", "--fd=3"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(RuntimeError, match="SERVEDECK_API_TOKEN_FILE"):
            with TestClient(app_no_tok):
                pass

    tok_path, _ = _write_token(tmp_path / "ok.tok")
    cfg_tok, _ = _make_settings(tmp_path, host="127.0.0.1", port=8011, token_file=tok_path)
    app_tok = _app.create_app(cfg_tok, registry=reg, control=_noop_control(), reconcile=False, poll=False, allow_test_host=True)
    monkeypatch.setattr(sys, "argv", ["uvicorn", "--uds", sock_path])
    with TestClient(app_tok):
        pass


def test_own_ports_pins_actual_bound_tcp_port_without_unioning_listen_port(tmp_path: Path) -> None:
    cfg, reg = _make_settings(tmp_path, host="127.0.0.1", port=8010)
    app = _app.create_app(cfg, registry=reg, control=_noop_control(), reconcile=False, poll=False)

    # RED: actual TCP bind port is 18055; default settings.listen_port=8010 must be refused for Host & Origin.
    st_host, _, body_host = _raw_asgi_request(
        app, headers=[(b"host", b"127.0.0.1:8010")], server=("127.0.0.1", 18055)
    )
    assert st_host == 403 and b"invalid_host" in body_host

    st_origin, _, body_origin = _raw_asgi_request(
        app,
        method="POST",
        path="/api/models/alpha/stop",
        headers=[(b"host", b"127.0.0.1:18055"), (b"origin", b"http://127.0.0.1:8010")],
        server=("127.0.0.1", 18055),
    )
    assert st_origin == 403 and b"cross_origin" in body_origin

    # GREEN: matching bound port 18055 succeeds for Host and same-origin POST.
    st_ok, _, _ = _raw_asgi_request(
        app, headers=[(b"host", b"127.0.0.1:18055")], server=("127.0.0.1", 18055)
    )
    assert st_ok == 200
    st_post, _, _ = _raw_asgi_request(
        app,
        method="POST",
        path="/api/models/alpha/stop",
        headers=[(b"host", b"127.0.0.1:18055"), (b"origin", b"http://127.0.0.1:18055")],
        server=("127.0.0.1", 18055),
    )
    assert st_post != 403


def test_encoded_slash_health_path_requires_bearer(tmp_path: Path) -> None:
    tok_path, _tok = _write_token(tmp_path / "ok.tok")
    cfg, reg = _make_settings(tmp_path, host="127.0.0.1", port=8011, token_file=tok_path)
    app = _app.create_app(cfg, registry=reg, control=_noop_control(), reconcile=False, poll=False)

    # RED: encoded slash %2f in raw_path does not qualify for the unauthenticated health exemption.
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/health",
        "raw_path": b"/api%2fhealth",
        "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:8011")],
        "server": ("127.0.0.1", 8011),
        "client": ("127.0.0.1", 50001),
    }
    statuses: list[int] = []

    async def run_scope() -> None:
        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                statuses.append(int(msg["status"]))

        await app(scope, receive, send)

    asyncio.run(run_scope())
    assert statuses == [401]

    # GREEN: literal /api/health without Authorization still returns minimal 200.
    st_lit, _, body_lit = _raw_asgi_request(app, headers=[(b"host", b"127.0.0.1:8011")])
    assert st_lit == 200 and body_lit == b'{"ok":true}'
