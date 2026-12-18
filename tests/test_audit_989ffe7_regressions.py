"""Regression proofs for the comprehensive servedeck audit (base 989ffe7).

Covers every Critical (C1-C3), High (H1-H16), Medium (M1-M21), and Low (L1-L6)
defect resolved in this branch using deterministic, local-only harnesses (no
live LLM, no GPU, no real systemd units, no outbound network).
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import re
import shutil
import subprocess
import time
import typing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from servedeck import __main__ as _main
from servedeck import app as _app
from servedeck import batch as _batch
from servedeck import capacity as _capacity
from servedeck import cli as _cli
from servedeck import control as _control
from servedeck import desired as _desired
from servedeck import discovery as _discovery
from servedeck import doctor as _doctor
from servedeck import gateway as _gateway
from servedeck import glm_policies as _glm
from servedeck import gpu as _gpu
from servedeck import kvcalc as _kvcalc
from servedeck import legacy_page as _legacy
from servedeck import limits as _limits
from servedeck import metrics as _metrics
from servedeck import models as _models
from servedeck import policies as _policies
from servedeck import settings as _settings
from servedeck import telemetry as _telemetry
from servedeck import units as _units
from servedeck import wire as _wire
from servedeck import xid_watch as _xid

REPO_ROOT = Path(__file__).resolve().parent.parent

BASE_TOML = """
[gpu]
total_mib = 100000
margin_mib = 1024

[builds.stock]
venv = "/opt/stock"
cuda_home = "/opt/stock/lib/python3.13/site-packages/nvidia/cu13"

[models.alpha]
id = "Alpha-Model"
aliases = ["alpha-alias"]
repo = "org/alpha"
slot = "main"
port = 8051
build = "stock"
ctx = 32768
util = 0.80
host_ram_gib = 64

[models.alpha.reasoning]
parser = "qwen3"
mirror_content = true

[models.alpha.tools]
parser = "qwen3_coder"

[models.glm]
id = "GLM-Model"
repo = "org/glm"
slot = "main"
port = 8052
build = "stock"
ctx = 327680
util = 0.90
kv_cache_bytes_per_token = 17200

[models.res]
id = "Res-Model"
repo = "org/res"
slot = "resident"
vram_mib = 4895
port = 8053
build = "stock"
ctx = 16384

[models.emb]
id = "Embed-Model"
repo = "org/emb"
slot = "resident"
vram_mib = 8000
port = 8054
build = "stock"
ctx = 8192
flags = ["--runner", "pooling", "--convert", "embed"]

[models.rr]
id = "Rerank-Model"
repo = "org/rr"
slot = "resident"
vram_mib = 6000
port = 8055
build = "stock"
ctx = 8192
flags = ["--runner=pooling", "--convert=classify"]
"""


def _write_token(path: Path, value: str = "S" * 40) -> tuple[Path, str]:
    path.write_text(value + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return path, value


def _make_settings(
    tmp_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8010,
    token: str | None = None,
    toml_text: str = BASE_TOML,
) -> _settings.Settings:
    models_path = tmp_path / "models.toml"
    models_path.write_text(toml_text, encoding="utf-8")
    state_dir = tmp_path / "state"
    state_dir.mkdir(exist_ok=True)
    tok_bytes = token.encode("ascii") if token is not None else None
    return _settings.Settings(
        listen_host=host,
        listen_port=port,
        models_path=models_path,
        state_dir=state_dir,
        unit_prefix="sd-test-",
        api_token=tok_bytes,
    )


def _mock_runtime_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_gpu, "total_mib", lambda: 100000)
    monkeypatch.setattr(_gpu, "free_mib", lambda: 96000)
    monkeypatch.setattr(_gpu, "compute_apps", lambda: [])
    monkeypatch.setattr(_gpu, "used_by_pids", lambda pids: 0)
    monkeypatch.setattr(_units, "list_units", lambda pattern, run=None, active_only=False: [])
    monkeypatch.setattr(_units, "show", lambda name, run=None: _units.UnitState(name=name))
    monkeypatch.setattr(_units, "manager_environment_names", lambda run=None: [])
    monkeypatch.setattr(_control, "http_probe", lambda port, timeout_s=1.0: None)
    monkeypatch.setattr(_control, "listener_pid", lambda port: None)
    monkeypatch.setattr(_control, "reap_offload_regions", lambda *a, **k: [])
    monkeypatch.setattr(_discovery, "discover_models", lambda hub_dir=None: [])


# --------------------------------------------------------------------------- #
# C1: Browser session auth flow, cookies, CSRF, rate limit, security headers
# --------------------------------------------------------------------------- #


def test_c1_browser_session_auth_lifecycle_and_csrf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_runtime_probes(monkeypatch)
    token = "T" * 48
    cfg = _make_settings(tmp_path, token=token)
    app = _app.create_app(cfg, reconcile=False, poll=False)

    with TestClient(app, base_url="http://127.0.0.1:8010") as client:
        # Non-browser GET / -> 401 JSON (preserves strict API contract)
        r_api = client.get("/", headers={"Accept": "application/json"})
        assert r_api.status_code == 401
        assert r_api.headers["content-type"].startswith("application/json")
        assert r_api.headers.get("x-content-type-options") == "nosniff"
        assert r_api.headers.get("x-frame-options") == "DENY"

        # Browser GET / -> 401 zero-JS HTML login form with login CSRF cookie & nonce CSP
        r_html = client.get("/", headers={"Accept": "text/html,application/xhtml+xml"})
        assert r_html.status_code == 401
        assert r_html.headers["content-type"].startswith("text/html")
        assert 'action="/api/auth/login"' in r_html.text
        assert "default-src 'none'" in r_html.headers.get("content-security-policy", "")
        assert "form-action 'self'" in r_html.headers.get("content-security-policy", "")
        m_csrf = re.search(r'name="csrf_token"\s+value="([^"]+)"', r_html.text)
        assert m_csrf is not None
        login_csrf = m_csrf.group(1)

        # GET /api/auth/session before login reports unauthenticated
        r_sess0 = client.get("/api/auth/session")
        assert r_sess0.status_code == 200
        assert r_sess0.json() == {
            "auth_required": True,
            "authenticated": False,
            "csrf_token": None,
        }

        # Form POST without valid login CSRF -> 403
        r_bad_csrf = client.post(
            "/api/auth/login",
            data={"token": token, "csrf_token": "wrong"},
            headers={"Origin": "http://127.0.0.1:8010"},
            follow_redirects=False,
        )
        assert r_bad_csrf.status_code == 403

        # Form POST with wrong token -> 401 HTML
        r_bad_tok = client.post(
            "/api/auth/login",
            data={"token": "wrong-token", "csrf_token": login_csrf},
            headers={"Origin": "http://127.0.0.1:8010"},
            follow_redirects=False,
        )
        assert r_bad_tok.status_code == 401
        assert "Invalid API token" in r_bad_tok.text
        m_csrf2 = re.search(r'name="csrf_token"\s+value="([^"]+)"', r_bad_tok.text)
        assert m_csrf2 is not None

        # Valid form POST -> 303 redirect to / + HttpOnly SameSite=Strict session cookie
        r_ok = client.post(
            "/api/auth/login",
            data={"token": token, "csrf_token": m_csrf2.group(1)},
            headers={"Origin": "http://127.0.0.1:8010"},
            follow_redirects=False,
        )
        assert r_ok.status_code == 303
        assert r_ok.headers["location"] == "/"
        set_cookie = "\n".join(r_ok.headers.get_list("set-cookie"))
        assert "servedeck_session=" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "SameSite=strict" in set_cookie or "SameSite=Strict" in set_cookie

        # Session cookie authenticates GET / and GET /api/state and returns csrf_token
        r_page = client.get("/", headers={"Accept": "text/html"})
        assert r_page.status_code == 200
        assert "Content-Security-Policy" in r_page.headers
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        r_sess1 = client.get("/api/auth/session")
        assert r_sess1.status_code == 200
        sess_body = r_sess1.json()
        assert sess_body["authenticated"] is True
        csrf_tok = sess_body["csrf_token"]
        assert isinstance(csrf_tok, str) and len(csrf_tok) >= 32

        # Cookie-authenticated POST without X-Servedeck-CSRF -> 403
        r_no_csrf = client.post(
            "/api/models/alpha/stop",
            headers={"Origin": "http://127.0.0.1:8010"},
        )
        assert r_no_csrf.status_code == 403

        # Cookie-authenticated POST with valid X-Servedeck-CSRF passes auth/CSRF (reaches 409 not_live)
        r_with_csrf = client.post(
            "/api/models/alpha/stop",
            headers={
                "Origin": "http://127.0.0.1:8010",
                "X-Servedeck-CSRF": csrf_tok,
            },
        )
        assert r_with_csrf.status_code == 409
        assert r_with_csrf.json()["error"]["reason"] == "not_live"

        # Logout revokes session and clears cookie
        r_out = client.post(
            "/api/auth/logout",
            headers={
                "Origin": "http://127.0.0.1:8010",
                "X-Servedeck-CSRF": csrf_tok,
            },
        )
        assert r_out.status_code == 200
        assert client.get("/api/state").status_code == 401


def test_c1_https_uses_host_prefix_secure_cookie_and_rate_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_runtime_probes(monkeypatch)
    token = "U" * 48
    cfg = _make_settings(tmp_path, token=token)
    app = _app.create_app(cfg, reconcile=False, poll=False)

    with TestClient(app, base_url="https://127.0.0.1:8010") as client:
        # 10 consecutive JSON login failures trigger 429 on attempt 11
        for _ in range(10):
            r = client.post(
                "/api/auth/login",
                json={"token": "bad"},
                headers={"Origin": "https://127.0.0.1:8010"},
            )
            assert r.status_code == 401
        r_429 = client.post(
            "/api/auth/login",
            json={"token": token},
            headers={"Origin": "https://127.0.0.1:8010"},
        )
        assert r_429.status_code == 429
        assert r_429.headers.get("retry-after") == "60"

        # Clear failures and confirm HTTPS sets __Host-servedeck_session; Secure
        app.state.rt.sessions.clear_failures("testclient")
        r_ok = client.post(
            "/api/auth/login",
            json={"token": token},
            headers={"Origin": "https://127.0.0.1:8010"},
        )
        assert r_ok.status_code == 200
        cookie_hdr = "\n".join(r_ok.headers.get_list("set-cookie"))
        assert "__Host-servedeck_session=" in cookie_hdr
        assert "Secure" in cookie_hdr


def test_c1_session_store_ttl_and_eviction() -> None:
    store = _app._SessionStore(abs_ttl_s=10.0, idle_ttl_s=2.0, max_sessions=2)
    s1, _ = store.create()
    s2, _ = store.create()
    s3, _ = store.create()
    # Oldest evicted when max_sessions=2 exceeded
    assert store.get(s1) is None
    assert store.get(s2) is not None
    assert store.get(s3) is not None
    # Idle timeout expires session
    rec = store.get(s2)
    assert rec is not None
    rec.last_seen -= 5.0
    assert store.get(s2) is None


# --------------------------------------------------------------------------- #
# C2 / H5 / H12: ModelSpecAdapter, _record_boot, Tier-3 fallback, KV cap sync
# --------------------------------------------------------------------------- #


def test_c2_h5_h12_model_spec_adapter_record_boot_and_kv_cap_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_runtime_probes(monkeypatch)
    cfg = _make_settings(tmp_path)
    reg = _models.load(cfg.models_path)
    rt = _app.build_runtime(cfg, registry=reg)

    # C2: ModelSpecAdapter exposes repo, host_ram_gib, build_name, kv_cache_bytes_per_token
    alpha = rt.specs.get("alpha")
    assert alpha.repo == "org/alpha"
    assert alpha.host_ram_gib == 64
    assert alpha.build_name == "stock"
    assert isinstance(alpha.build_name, str)

    glm = rt.specs.get("glm")
    assert glm.kv_cache_bytes_per_token == 17200

    # H12: overriding --max-model-len via start() recomputes --kv-cache-memory-bytes
    captured_argv: list[list[str]] = []
    monkeypatch.setattr(
        _units,
        "start_transient",
        lambda unit, argv, env, **kw: (captured_argv.append(list(argv)), None)[1],
    )
    monkeypatch.setattr(
        rt.control,
        "wait_ready",
        lambda key, **kw: _control.StartResult(
            key=key,
            unit=rt.control.unit_for(key),
            util=0.90,
            argv=list(captured_argv[-1]),
            ready=True,
            elapsed_s=1.0,
        ),
    )
    monkeypatch.setattr(_units, "journal_tail", lambda unit, n=400: [])
    base_argv = glm.render_argv(0.90, glm.port)
    idx_kv = base_argv.index("--kv-cache-memory-bytes")
    assert base_argv[idx_kv + 1] == str(327680 * 17200)
    res_glm = rt.control.start("glm", util=0.90, argv_overrides={"--max-model-len": "65536"})
    assert isinstance(res_glm, _control.StartResult) and res_glm.ready is True
    assert captured_argv
    overridden = captured_argv[0]
    assert overridden[overridden.index("--max-model-len") + 1] == "65536"
    assert overridden[overridden.index("--kv-cache-memory-bytes") + 1] == str(65536 * 17200)

    # C2 + H5: _record_boot writes valid str backend & fallback weights_gib even with empty store
    m_path = tmp_path / "state" / "measurements.json"
    monkeypatch.setattr(_discovery, "default_measurements_path", lambda: m_path)
    monkeypatch.setenv("SERVEDECK_GPU_TOTAL_MIB", "97887")
    _limits.reset()
    fake_entry = type(
        "FakeEntry",
        (),
        {
            "repo_id": "org/alpha",
            "backend": "stock",
            "model_type": "qwen3",
            "architectures0": "Qwen3ForCausalLM",
            "max_position_embeddings": 32768,
            "safetensors_gib": 20.0,
            "snapshot_path": None,
            "servable": True,
        },
    )()
    monkeypatch.setattr(_discovery, "discover_models", lambda hub_dir=None: [fake_entry])
    journal = [
        "INFO: Free memory on device (90.00/94.97 GiB) on startup. Desired GPU memory utilization is (0.8, 75.98 GiB). Actual usage is 20.40 GiB for weight, 1.50 GiB for peak activation, 0.20 GiB for non-torch memory, and 1.10 GiB for CUDAGraph memory.",
        "INFO: Available KV cache memory: 52.78 GiB",
        "INFO: GPU KV cache size: 524,288 tokens",
        "INFO: Maximum concurrency for 32,768 tokens per request: 16.00x",
    ]
    monkeypatch.setattr(_units, "journal_since", lambda unit, since, run=None: journal)

    rt.control._record_boot(
        "alpha",
        alpha,
        "sd-test-alpha",
        alpha.render_argv(0.80, alpha.port),
        "2026-09-18 00:00:00",
    )
    _limits.reset()
    saved = json.loads(m_path.read_text(encoding="utf-8"))
    assert len(saved) == 1
    obs = saved[0]
    assert isinstance(obs["backend"], str) and obs["backend"] == "stock"
    assert obs["repo_id"] == "org/alpha"
    assert obs["model_key"] == "alpha"
    assert obs["measured"]["weights_gib"] is not None and obs["measured"]["weights_gib"] > 0

    # H5 + M14: resolve_inputs isolates observations by kv_cache_dtype/model_key & falls back to Tier-3 weights
    obs_fp8 = json.loads(json.dumps(obs))
    obs_fp8["inputs"]["kv_cache_dtype"] = "fp8"
    obs_fp8["measured"]["weights_gib"] = None
    resolved_auto = _discovery.resolve_inputs(
        "org/alpha",
        util=0.80,
        ctx=32768,
        observations=[obs_fp8],
        kv_cache_dtype="auto",
        model_key="alpha",
        discovered=[fake_entry],
    )
    assert resolved_auto.kv_source != "measured"
    assert resolved_auto.weights_source == "estimated"
    assert resolved_auto.weights_gib == pytest.approx(20.0 * 1.01, rel=1e-2)


def test_c2_host_ram_gib_enforced_through_real_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_runtime_probes(monkeypatch)
    monkeypatch.setattr(_control, "mem_available_gib", lambda: 12.0)
    cfg = _make_settings(tmp_path)
    reg = _models.load(cfg.models_path)
    rt = _app.build_runtime(cfg, registry=reg)

    res = rt.control.start("alpha")
    assert isinstance(res, _control.Refusal)
    assert res.reason == "not_enough_host_ram"
    assert "64" in res.message


# --------------------------------------------------------------------------- #
# C3: reconcile=False suppresses _recover_desired
# --------------------------------------------------------------------------- #


@pytest.mark.anyio
async def test_c3_reconcile_false_blocks_recover_desired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_runtime_probes(monkeypatch)
    cfg = _make_settings(tmp_path)
    app = _app.create_app(cfg, reconcile=False, poll=False)
    rt = app.state.rt
    assert rt.reconcile_enabled is False

    _desired.save(_desired.Desired(main="alpha"), cfg.desired_path)
    called: list[str] = []
    monkeypatch.setattr(rt.control, "start", lambda key, **kw: called.append(key))

    _app._recover_desired(rt)
    assert called == []


# --------------------------------------------------------------------------- #
# H1 / M1 / M3 / M4: Host allowlist, UDS, IPv6 bracket, proxy health, dup Origin
# --------------------------------------------------------------------------- #


def test_h1_m1_m3_m4_security_guard_and_bind_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M1: IPv6 bracket stripping for uvicorn
    assert _main._bind_host("[::1]") == "::1"
    assert _main._bind_host("127.0.0.1") == "127.0.0.1"
    assert _main._bind_host("[fe80::1]") == "fe80::1"

    _mock_runtime_probes(monkeypatch)
    token = "V" * 48
    monkeypatch.setenv("SERVEDECK_EXTRA_HOSTS", "deck.local,proxy.internal:8443")
    cfg = _make_settings(tmp_path, host="0.0.0.0", port=8010, token=token)
    monkeypatch.setattr(_app, "_local_interface_ips", lambda: {"192.168.1.50"})
    app = _app.create_app(cfg, reconcile=False, poll=False)

    with TestClient(app, base_url="http://127.0.0.1:8010") as client:
        auth = {"Authorization": f"Bearer {token}"}
        # H1: SERVEDECK_EXTRA_HOSTS admits host, host:443, and explicit host:port
        for host_hdr in ("deck.local", "deck.local:443", "deck.local:8010", "proxy.internal:8443", "192.168.1.50:8010"):
            r = client.get("/api/health", headers={**auth, "Host": host_hdr})
            assert r.status_code == 200, (host_hdr, r.text)

        # Wildcard literal 0.0.0.0 stays rejected
        assert client.get("/api/health", headers={**auth, "Host": "0.0.0.0:8010"}).status_code == 403

        # M3: Reverse-proxied /api/health, /health, /ping require auth even from loopback client
        for probe_path in ("/api/health", "/health", "/ping"):
            r_fwd = client.get(probe_path, headers={"X-Forwarded-For": "203.0.113.9"})
            assert r_fwd.status_code == 401, (probe_path, r_fwd.status_code)
            r_ext = client.get(probe_path, headers={"Host": "deck.local"})
            assert r_ext.status_code == 401, (probe_path, r_ext.status_code)

        # Direct loopback /api/health without proxy headers still works unauthenticated (stripped)
        # (Use raw ASGI scope with real loopback client IP rather than TestClient's "testclient")
        direct_scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/health",
            "raw_path": b"/api/health",
            "query_string": b"",
            "headers": [(b"host", b"127.0.0.1:8010")],
            "client": ("127.0.0.1", 55001),
            "server": ("127.0.0.1", 8010),
        }
        status_buf = []
        body_buf = []

        async def _run_direct():
            async def recv():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def snd(msg):
                if msg["type"] == "http.response.start":
                    status_buf.append(msg["status"])
                elif msg["type"] == "http.response.body":
                    body_buf.append(msg.get("body", b""))

            await app(direct_scope, recv, snd)

        asyncio.run(_run_direct())
        assert status_buf == [200]
        assert json.loads(b"".join(body_buf)) == {"ok": True}

    # H1: --uds scope with portless loopback Host is allowed
    uds_cfg = _make_settings(tmp_path, host="127.0.0.1", port=8010, token=token)
    uds_app = _app.create_app(uds_cfg, reconcile=False, poll=False)

    async def _call_asgi(asgi_app, scope: dict[str, Any]) -> tuple[int, bytes]:
        status = 0
        chunks: list[bytes] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            nonlocal status
            if msg["type"] == "http.response.start":
                status = msg["status"]
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        await asgi_app(scope, receive, send)
        return status, b"".join(chunks)

    uds_scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/health",
        "raw_path": b"/api/health",
        "query_string": b"",
        "headers": [
            (b"host", b"localhost"),
            (b"authorization", f"Bearer {token}".encode("ascii")),
        ],
        "client": None,
        "server": ("/run/user/1000/servedeck.sock", None),
    }
    status_uds, _ = asyncio.run(_call_asgi(uds_app, uds_scope))
    assert status_uds == 200

    # M4: Duplicate Origin headers are rejected with 403
    dup_origin_scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/models/alpha/stop",
        "raw_path": b"/api/models/alpha/stop",
        "query_string": b"",
        "headers": [
            (b"host", b"127.0.0.1:8010"),
            (b"authorization", f"Bearer {token}".encode("ascii")),
            (b"origin", b"http://127.0.0.1:8010"),
            (b"origin", b"https://evil.example"),
        ],
        "client": ("127.0.0.1", 55000),
        "server": ("127.0.0.1", 8010),
    }
    status_dup, _ = asyncio.run(_call_asgi(uds_app, dup_origin_scope))
    assert status_dup == 403


# --------------------------------------------------------------------------- #
# H2 / H3 / L1 / L2 / L3 / M5 / M6 / M7: Gateway, Policies, GLM, Metrics
# --------------------------------------------------------------------------- #


def test_h2_dot_segment_rejection_after_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_runtime_probes(monkeypatch)
    token = "W" * 48
    cfg = _make_settings(tmp_path, token=token)
    app = _app.create_app(cfg, reconcile=False, poll=False)

    with TestClient(app, base_url="http://127.0.0.1:8010") as client:
        # Unauthenticated encoded slash stays 401 (no auth bypass or oracle)
        assert client.get("/api%2fhealth").status_code == 401
        # Authenticated dot-segment traversal is rejected with 400 invalid_path
        auth = {"Authorization": f"Bearer {token}"}
        r = client.get("/v1/chat/%2e%2e/health", headers=auth)
        assert r.status_code == 400
        body_err = r.json()
        assert body_err == {"error": "invalid_path"} or (
            isinstance(body_err.get("error"), dict) and body_err["error"].get("code") == "invalid_path"
        )


@pytest.mark.anyio
async def test_h3_peek_model_single_large_chunk() -> None:
    big_prefix = "x" * (_gateway._MODEL_SCAN_LIMIT + 128)
    payload = json.dumps({"model": "alpha", "prompt": big_prefix}).encode("utf-8")

    class _SingleChunkReq:
        method = "POST"

        async def stream(self):
            yield payload

    model, prefix, _rest = await _gateway._peek_model(_SingleChunkReq())  # type: ignore[arg-type]
    assert model == "alpha"
    assert prefix == payload


def test_l2_l3_m7_gateway_pooling_rerank_and_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # M7: non-list messages doesn't raise TypeError
    assert _policies._approx_prompt_tokens({"messages": 123}) == 0
    assert _policies._approx_prompt_tokens({"messages": ["not-a-dict", {"content": "hello"}]}) >= 0

    # L3: model-less chat never routes to a pooling resident
    emb_route = _gateway.Route(
        model_id="Embed-Model",
        port=8054,
        policies=_gateway.RoutePolicies(ctx=8192),
        live=True,
        is_pooling=True,
    )

    class _OnlyEmbTable:
        def main(self):
            return None

        def live_routes(self):
            return [emb_route]

    assert _gateway._model_less_route(_OnlyEmbTable(), path="/v1/chat/completions") is None  # type: ignore[arg-type]
    assert _gateway._model_less_route(_OnlyEmbTable(), path="/v1/embeddings") is emb_route  # type: ignore[arg-type]

    # L2: unprefixed /rerank and /score are registered gateway paths
    assert "/rerank" in _gateway._EXTRA_PATHS
    assert "/score" in _gateway._EXTRA_PATHS
    _mock_runtime_probes(monkeypatch)
    tok = "R" * 48
    cfg = _make_settings(tmp_path, token=tok)
    app = _app.create_app(cfg, reconcile=False, poll=False)
    auth = {"Authorization": f"Bearer {tok}"}
    with TestClient(app, base_url="http://127.0.0.1:8010") as client:
        # With no model running, POST /rerank reaches gateway (503) rather than 404/405
        r_rr = client.post("/rerank", json={"model": "Rerank-Model", "query": "q", "documents": ["a"]}, headers=auth)
        assert r_rr.status_code == 503
        r_sc = client.post("/score", json={"model": "Rerank-Model", "text_1": "a", "text_2": "b"}, headers=auth)
        assert r_sc.status_code == 503


@pytest.mark.anyio
async def test_l1_glm_policies_completions_done_ordering_and_capture_ring(tmp_path: Path) -> None:
    pol = _gateway.RoutePolicies(ctx=327680, sanitize_tool_tags=True, restore_reasoning=False, capture=False)

    async def _gen(chunks: list[bytes]):
        for ch in chunks:
            yield ch

    # Streaming /v1/completions text counts as content (not answerless)
    st1 = _glm.GlmState()
    hook1 = _glm.begin(pol, model_id="GLM-Model", state=st1, responses_api=False)
    assert hook1 is not None
    out = b"".join([
        ch
        async for ch in hook1.sse(
            _gen([b'data: {"choices":[{"text":"hello","finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'])
        )
    ])
    assert b"hello" in out
    assert st1.stats().get("answerless_turns", 0) == 0

    # Held-back _carry flushes BEFORE data: [DONE]
    st2 = _glm.GlmState()
    hook2 = _glm.begin(pol, model_id="GLM-Model", state=st2, responses_api=False)
    assert hook2 is not None
    full = b"".join([
        ch
        async for ch in hook2.sse(
            _gen([
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"p\\":1}<arg_"}}]}}]}\n\n',
                b"data: [DONE]\n\n",
            ])
        )
    ])
    assert b"<arg_" in full
    assert full.index(b"<arg_") < full.index(b"data: [DONE]")

    # CaptureRing unlinks stale resp-{turn}.json on wraparound
    ring = _glm.CaptureRing(tmp_path / "cap", size=2)
    t0 = ring.next_turn()
    ring.write("req", t0, {"t": 0})
    ring.write("resp", t0, {"r": 0})
    t1 = ring.next_turn()
    ring.write("req", t1, {"t": 1})
    ring.write("resp", t1, {"r": 1})
    t2 = ring.next_turn()
    assert t2 == t0
    ring.write("req", t2, {"t": 2})
    assert not (tmp_path / "cap" / f"resp-{t2}.json").exists()


@pytest.mark.anyio
async def test_m5_m6_metrics_nonfinite_and_new_process_clears_last() -> None:
    # M6: NaN and Inf samples are ignored by parse_prometheus
    parsed = _metrics.parse_prometheus(
        'vllm:num_requests_running 2\n'
        'vllm:gpu_cache_usage_perc NaN\n'
        'vllm:prompt_tokens_total +Inf\n'
        'vllm:generation_tokens_total -Inf\n'
    )
    assert "vllm:num_requests_running" in parsed
    assert "vllm:gpu_cache_usage_perc" not in parsed
    assert "vllm:prompt_tokens_total" not in parsed
    assert "vllm:generation_tokens_total" not in parsed

    # M6: _frame scrubs NaN/Inf to null instead of emitting invalid JSON
    frame = _app._frame("state", {"ok": True, "bad": float("nan"), "inf": float("inf")})
    data_line = next(line for line in frame.decode().splitlines() if line.startswith("data: "))
    decoded = json.loads(data_line[6:])
    assert decoded == {"ok": True, "bad": None, "inf": None}

    # M5: is_new_process clears _last stale values even after a failed scrape
    now = [100.0]
    poller = _metrics.MetricsPoller("http://127.0.0.1:8051", monotonic=lambda: now[0], wall=lambda: now[0])
    responses: list[Any] = [
        "process_start_time_seconds 1000\nvllm:generation_tokens_total 0\nvllm:prompt_tokens_total 0\n",
        "process_start_time_seconds 1000\nvllm:generation_tokens_total 200\nvllm:prompt_tokens_total 100\n",
        OSError("down"),
        "process_start_time_seconds 2000\nvllm:generation_tokens_total 0\nvllm:prompt_tokens_total 0\n",
    ]
    idx = [0]

    def handler(_req: httpx.Request) -> httpx.Response:
        item = responses[idx[0]]
        idx[0] += 1
        if isinstance(item, Exception):
            raise httpx.ConnectError(str(item))
        return httpx.Response(200, text=item)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await poller.scrape(client)
        now[0] = 102.0
        s2 = await poller.scrape(client)
        assert s2.gen_tok_s_last == pytest.approx(100.0)
        now[0] = 104.0
        await poller.scrape(client)
        now[0] = 106.0
        s_new = await poller.scrape(client)
        assert s_new.gen_tok_s_last is None
        assert poller._last == {}


# --------------------------------------------------------------------------- #
# H9 / H10 / H11 / H14 / M8 / M9 / M10 / M11 / M12: Control & App lifecycle
# --------------------------------------------------------------------------- #


def test_h10_h11_h14_m8_m9_m11_m12_control_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_runtime_probes(monkeypatch)
    cfg = _make_settings(tmp_path)
    reg = _models.load(cfg.models_path)
    rt = _app.build_runtime(cfg, registry=reg)

    # M11: apply_argv_overrides updates/removes ALL duplicates; --flag=val offload conflict caught
    argv = ["vllm", "serve", "m", "--max-num-seqs", "1", "--max-num-seqs", "4", "--cpu-offload-gb=10", "--kv-offloading-size=20"]
    updated = _control.apply_argv_overrides(argv, {"--max-num-seqs": "16"})
    assert updated.count("--max-num-seqs") == 1
    assert updated[updated.index("--max-num-seqs") + 1] == "16"
    assert _control._has_argv_flag(argv, "--cpu-offload-gb")
    assert _control._has_argv_flag(argv, "--kv-offloading-size")

    # M11: bool util rejected before float() coercion
    res_bool = rt.control.start("alpha", util=True)  # type: ignore[arg-type]
    assert isinstance(res_bool, _control.Refusal)
    assert res_bool.reason == "not_enough_vram"
    assert "must be a number" in res_bool.message

    # M11: 2-decimal rounding budget check prevents 0.9551 -> 0.96 overshooting free VRAM
    alpha_spec = rt.specs.get("alpha")
    # Unrounded 0.9551 * 100000 + 512 = 96022 <= 96100, but 2-decimal rounded 0.96 -> 96512 > 96100 -> refused!
    rt.control._free_mib = lambda: 96100
    u_res = rt.control.compute_util(alpha_spec, requested_util=0.9551)
    assert isinstance(u_res, _control.Refusal) and u_res.reason == "not_enough_vram"

    # H14: switch() propagates requested key when stop(holder) fails
    holder = _control.LiveModel(key="glm", unit="sd-test-glm", port=8052, state="active", pid=101, ready=True, restarts=0)
    monkeypatch.setattr(rt.control, "live", lambda: [holder])
    monkeypatch.setattr(
        rt.control,
        "stop",
        lambda k, **kw: _control.Refusal(reason="stop_failed", message="stuck", key=k),
    )
    sw = rt.control.switch("alpha")
    assert isinstance(sw, _control.Refusal)
    assert sw.reason == "stop_failed"
    assert sw.key == "alpha"
    assert sw.live_key == "glm"

    # H10: restart_resident stops, waits for release, and restarts without touching main
    events: list[str] = []
    monkeypatch.setattr(
        rt.control,
        "stop",
        lambda k, **kw: (events.append(f"stop:{k}:{kw.get('forget_intent')}"), _control.StopResult(key=k, unit=f"sd-test-{k}", was_live=True, held_mib=4000))[1],
    )
    monkeypatch.setattr(
        rt.control,
        "_wait_for_release",
        lambda **kw: (events.append(f"wait:{kw.get('held_mib')}"), (True, 0.1, 96000, None))[1],
    )
    monkeypatch.setattr(
        rt.control,
        "start",
        lambda k, **kw: (events.append(f"start:{k}"), _control.StartResult(key=k, unit="sd-test-res", util=0.05, argv=[], ready=True, elapsed_s=1.0))[1],
    )
    rr = rt.control.restart_resident("res")
    assert isinstance(rr, _control.SwitchResult)
    assert events == ["stop:res:False", "wait:4000", "start:res"]

    # H11: reconcile stops iterating when a boot returns aborted=True
    reconcile_calls: list[str] = []
    monkeypatch.setattr(rt.control, "live", lambda: [])
    monkeypatch.setattr(
        _desired,
        "load",
        lambda path: _desired.Desired(main="alpha", residents=["res"]),
    )
    monkeypatch.setattr(
        rt.control,
        "start",
        lambda k, **kw: (
            reconcile_calls.append(k),
            _control.StartResult(key=k, unit=f"sd-test-{k}", util=0.05, argv=[], ready=False, elapsed_s=0.1, aborted=True),
        )[1],
    )
    rec = rt.control.reconcile()
    assert reconcile_calls == ["res"]
    assert "alpha" not in rec.started

    # M8: generation-pinned abort ignores stale generation
    rt.control._boot_gen["alpha"] = 7
    rt.control._booting.add("alpha")
    gen = rt.control.boot_generation("alpha")
    assert gen == 7
    assert rt.control.abort("alpha", stop_unit=False, generation=gen + 99) is False
    assert rt.control.abort("alpha", stop_unit=False, generation=gen) is True

    # M9: Control.shutdown() interrupts _sleep_interruptible immediately
    t0 = time.monotonic()
    rt.control.shutdown()
    assert rt.control._sleep_interruptible(30.0) is True
    assert time.monotonic() - t0 < 0.5

    # M12: JournalStream.close() always closes proc.stdout
    class _FakeStdout:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = _FakeStdout()

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    js = _units.JournalStream(proc=_FakeProc())  # type: ignore[arg-type]
    js.close()
    assert js._proc.stdout.closed is True


def test_h10_m10_legacy_stop_isolation_and_comparable_volatile_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_runtime_probes(monkeypatch)
    cfg = _make_settings(tmp_path)
    _app.create_app(cfg, reconcile=False, poll=False)

    # M10: _comparable ignores volatile top-level uptime_s, server_uptime_s, gpu, vllm, boot.elapsed_s
    doc1 = {
        "generated_at": 1.0,
        "uptime_s": 10,
        "server_uptime_s": 10,
        "gpu": {"free_mib": 90000},
        "gpu_v1": {"free_mib": 90000},
        "vllm": {"gen_tok_s": 10.0, "prefill_tok_s": 50.0, "kv_usage_perc": 0.1, "gen_last_age_s": 2.0},
        "boot": {"state": "booting", "elapsed_s": 5.0},
        "headroom": {"free_mib": 90000, "full_context_requests": 4},
        "models": [{"key": "alpha", "uptime_s": 10, "live": True}],
    }
    doc2 = {
        "generated_at": 99.0,
        "uptime_s": 99,
        "server_uptime_s": 99,
        "gpu": {"free_mib": 88000},
        "gpu_v1": {"free_mib": 88000},
        "vllm": {"gen_tok_s": 99.0, "prefill_tok_s": 500.0, "kv_usage_perc": 0.5, "gen_last_age_s": 40.0},
        "boot": {"state": "booting", "elapsed_s": 99.0},
        "headroom": {"free_mib": 88000, "full_context_requests": 4},
        "models": [{"key": "alpha", "uptime_s": 99, "live": True}],
    }
    assert _app._comparable(doc1) == _app._comparable(doc2)

    # H10: POST /api/server/stop with explicit stopped resident key must NOT stop live main model
    tok_h10 = "H" * 48
    cfg_h10 = _make_settings(tmp_path, token=tok_h10)
    app_h10 = _app.create_app(cfg_h10, reconcile=False, poll=False)
    rt_h10 = app_h10.state.rt
    main_live = _control.LiveModel(key="alpha", unit="sd-test-alpha", port=8051, state="active", pid=100, ready=True, restarts=0)
    monkeypatch.setattr(rt_h10.control, "live", lambda: [main_live])
    stopped: list[str] = []
    monkeypatch.setattr(rt_h10.control, "stop", lambda k, **kw: stopped.append(k))
    auth_h10 = {"Authorization": f"Bearer {tok_h10}", "Origin": "http://127.0.0.1:8010"}

    with TestClient(app_h10, base_url="http://127.0.0.1:8010") as client:
        r = client.post(
            "/api/server/stop",
            json={"key": "res"},
            headers=auth_h10,
        )
        assert r.status_code == 409
        assert stopped == []

        # M13: api_estimate rejects unknown key without repo_id with 404
        r_est = client.post(
            "/api/capacity/estimate",
            json={"key": "does-not-exist", "util": 0.9, "ctx": 32768},
            headers=auth_h10,
        )
        assert r_est.status_code == 404


# --------------------------------------------------------------------------- #
# H4 / H13 / H15 / M2 / M18 / M19 / M20 / L4 / L5 / L6: CLI, Wire, Doctor, Ops
# --------------------------------------------------------------------------- #


def test_h4_m2_cli_auth_headers_403_no_fallback_and_help_lazy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tok_path, tok = _write_token(tmp_path / "t.tok")
    monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(tok_path))
    _settings.reset()
    try:
        # H4: loopback gets Bearer; remote http:// never gets Bearer
        assert _cli._auth_headers("http://127.0.0.1:8010/api/state") == {"Authorization": f"Bearer {tok}"}
        assert _cli._auth_headers("http://evil.example:8010/api/state") == {}
        assert _cli._auth_headers("https://remote.example/api/state") == {"Authorization": f"Bearer {tok}"}

        # M2: --help works even when SERVEDECK_API_TOKEN_FILE is unreadable/missing
        monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(tmp_path / "missing.tok"))
        _settings.reset()
        with pytest.raises(SystemExit) as exc:
            _cli.build_parser().parse_args(["--help"])
        assert exc.value.code == 0

        # M2: 403 from dashboard raises _UnauthorizedError instead of falling back locally
        monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(tok_path))
        _settings.reset()
        monkeypatch.setattr(
            httpx,
            "get",
            lambda url, **kw: httpx.Response(403, json={"error": "forbidden"}),
        )
        with pytest.raises(_cli._UnauthorizedError):
            _cli._get_json("http://127.0.0.1:8010", "/api/health")
    finally:
        _settings.reset()


def test_h13_cli_smoke_reasoning_pooling_and_error_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _make_settings(tmp_path)

    # 1. Reasoning model returning reasoning_content without content passes (and uses max_tokens >= 512)
    seen_payloads: list[dict[str, Any]] = []

    def handler_reason(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Alpha-Model"}]})
        body = json.loads(req.content)
        seen_payloads.append(body)
        if "tools" in body:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"tool_calls": [{"function": {"name": "ping", "arguments": "{}"}}]}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": None, "reasoning_content": "thinking..."}}]},
        )

    args = _cli.build_parser().parse_args(["smoke", "--models-toml", str(cfg.models_path), "alpha"])
    rc = _cli._cmd_smoke(args, transport=httpx.MockTransport(handler_reason))
    assert rc == 0
    assert seen_payloads[0]["max_tokens"] >= 512

    # 2. Pooling embedder uses /v1/embeddings instead of /v1/chat/completions
    seen_paths: list[str] = []

    def handler_emb(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Embed-Model"}]})
        if req.url.path == "/v1/embeddings":
            return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2, 0.3]}]})
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "wrong route"}})

    args_emb = _cli.build_parser().parse_args(["smoke", "--models-toml", str(cfg.models_path), "emb"])
    assert _cli._cmd_smoke(args_emb, transport=httpx.MockTransport(handler_emb)) == 0
    assert "/v1/embeddings" in seen_paths
    assert "/v1/chat/completions" not in seen_paths

    # 3. _error_of formats OpenAI error envelopes without printing "None:"
    resp = httpx.Response(404, json={"error": {"code": "model_not_found", "message": "missing"}})
    assert "None" not in _cli._error_of(resp)
    assert "model_not_found" in _cli._error_of(resp)


def test_h15_m2_wire_crlf_trailing_ws_quoted_key_comments_and_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tomllib

    tok_path, _ = _write_token(tmp_path / "tok")
    cfg = _make_settings(tmp_path, token=None)
    reg = _models.load(cfg.models_path)

    # M2: backup_root() tracks SERVEDECK_STATE_DIR dynamically
    monkeypatch.setenv("SERVEDECK_STATE_DIR", str(tmp_path / "s1"))
    _settings.reset()
    assert _wire.backup_root() == tmp_path / "s1" / "backups"
    monkeypatch.setenv("SERVEDECK_STATE_DIR", str(tmp_path / "s2"))
    _settings.reset()
    assert _wire.backup_root() == tmp_path / "s2" / "backups"

    # H15: Codex with CRLF, quoted top-level "model", and retired [profiles.alpha]
    codex_in = (
        '"model" = "o3"\r\n'
        'model_provider = "old"\r\n'
        '\r\n'
        f'{_wire._OWNED_COMMENT}\r\n'
        '[profiles.alpha]\r\n'
        'model = "Alpha-Model"\r\n'
    )
    monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(tok_path))
    _settings.reset()
    resolve_ctx = lambda m: m.ctx if isinstance(m.ctx, int) else 32768
    codex_out = _wire.render_codex(reg, codex_in, resolve_ctx=resolve_ctx)
    parsed_codex = tomllib.loads(codex_out)
    assert parsed_codex["model"] == "main"
    assert "profiles" not in parsed_codex
    assert parsed_codex["model_providers"]["servedeck"]["env_key"] == "SERVEDECK_API_TOKEN"
    # No secret written to disk
    assert tok_path.read_text().strip() not in codex_out

    # H15: Kimi with CRLF, trailing spaces on [thinking], retired pooling table, and cloud default with comment
    kimi_in = (
        'default_model = "kimi-code/k3" # not servedeck/main\r\n'
        '\r\n'
        '[thinking]   \r\n'
        'effort = "low"\r\n'
        '\r\n'
        f'{_wire._OWNED_COMMENT}\r\n'
        '[models."servedeck/emb"]\r\n'
        'provider = "servedeck"\r\n'
        'model = "Embed-Model"\r\n'
    )
    kimi_out = _wire.render_kimi(reg, kimi_in, resolve_ctx=resolve_ctx)
    parsed_kimi = tomllib.loads(kimi_out)
    assert parsed_kimi["default_model"] == "kimi-code/k3"
    assert parsed_kimi["thinking"]["enabled"] is True
    assert parsed_kimi["thinking"]["effort"] == "low"
    assert "servedeck/emb" not in parsed_kimi["models"]
    assert parsed_kimi["providers"]["servedeck"]["api_key"] == "${SERVEDECK_API_TOKEN}"
    _settings.reset()


def test_h4_m18_doctor_no_token_leak_pooling_exclusion_and_failed_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M18: 0.0.0.0 is not loopback
    assert "0.0.0.0" not in _doctor._LOOPBACK_HOSTS
    assert not _doctor.is_local_ref("http://0.0.0.0:8010/v1/models")

    # H4: check_port never sends Bearer token to model ports
    tok_path, _ = _write_token(tmp_path / "tok")
    monkeypatch.setenv("SERVEDECK_API_TOKEN_FILE", str(tok_path))
    _settings.reset()
    seen_headers: list[dict[str, str]] = []

    def fake_get(url: str, timeout: float = 2.0, headers: dict[str, str] | None = None):
        seen_headers.append(dict(headers or {}))
        return httpx.Response(200, json={"data": [{"id": "Alpha-Model"}]})

    monkeypatch.setattr(httpx, "get", fake_get)
    cfg = _make_settings(tmp_path)
    reg = _models.load(cfg.models_path)
    r_port = _doctor.check_port(reg.models["alpha"])
    assert r_port.ok is True
    assert seen_headers == [{}]

    # M18: check_model_units respects unit_prefix and flags failed units
    def fake_run(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=argv,
            returncode=0,
            stdout=(
                "sd-test-alpha.service loaded failed failed vLLM alpha\n"
                "sd-test-stray.service loaded active running vLLM stray\n"
            ),
            stderr="",
        )

    rows = _doctor.check_model_units(reg, run=fake_run, unit_prefix="sd-test-")
    by_name = {r.name: r for r in rows}
    assert by_name["unit (sd-test-alpha)"].ok is False
    assert "failed" in by_name["unit (sd-test-alpha)"].detail
    assert by_name["unit (sd-test-stray)"].ok is False
    _settings.reset()


def test_m19_m20_l4_l5_l6_ops_and_validation_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # L5: GPU Xid regex ignores earlier ": <num>," and matches comma-less Xids
    fake_jctl = lambda argv: subprocess.CompletedProcess(
        args=argv,
        returncode=0,
        stdout=(
            "2026-09-12T10:00:00Z host kernel: [cpu: 0, ok] NVRM: Xid (PCI:0000:01:00): 79, pid=123\n"
            "2026-09-12T10:00:01Z host kernel: NVRM: Xid (PCI:0000:01:00): 154\n"
        ),
        stderr="",
    )
    xids = _gpu.xid_events("-1h", run=fake_jctl)
    assert [e.code for e in xids] == [79, 154]

    # M19: xid_watch preserves same-timestamp Xids, skips corrupt crash reports, handles naive ISO timestamps
    seen_lines = (
        "2026-09-12T10:00:00+00:00 host kernel: NVRM: Xid (PCI:0000:01:00): 79, pid=1\n"
        "2026-09-12T10:00:00+00:00 host kernel: NVRM: Xid (PCI:0000:01:00): 154, pid=2\n"
    )
    w = _xid.XidWatcher(
        state_dir=tmp_path / "xstate",
        run=lambda argv: subprocess.CompletedProcess(args=argv, returncode=0, stdout=seen_lines, stderr=""),
        units_runner=lambda argv: subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr=""),
    )
    first = w.scan_once()
    assert len(first) == 2
    assert w.scan_once() == []

    cstate = tmp_path / "cstate"
    cdir = cstate / "crash_reports"
    cdir.mkdir(parents=True, exist_ok=True)
    good = cdir / "2026-09-12T10-00-00Z-xid79.json"
    good.write_text(json.dumps({"anchor_ts": "2026-09-12T10:00:00", "xid": {"code": 79, "severity": "reboot"}}))
    corrupt = cdir / "2026-09-12T11-00-00Z-xid79.json"
    corrupt.write_text("{corrupt json")
    latest = _xid.last_crash_report(state_dir=cstate)
    assert latest is not None and latest["xid"]["code"] == 79
    # Naive timestamp in crash report compared cleanly against aware boot_time
    boot_dt = datetime(2026, 9, 12, 9, 0, 0, tzinfo=timezone.utc)
    res_xid = _xid.check_fatal_xid_needs_reboot(state_dir=cstate, boot_time=boot_dt)
    assert res_xid.ok is False

    # M20: batch.fetch_load catches http.client.HTTPException
    monkeypatch.setattr(_batch.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(http.client.RemoteDisconnected("bye")))
    assert _batch.fetch_load("http://127.0.0.1:8010/metrics") is None

    # M20: telemetry default_runner catches PermissionError & samples_since(tail=0) returns []
    monkeypatch.setattr(_telemetry.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(PermissionError("denied")))
    proc_perm = _telemetry.default_runner()(["nvidia-smi"])
    assert proc_perm.returncode != 0 and "denied" in proc_perm.stderr
    tstate = tmp_path / "telstate"
    tdir = tstate / "telemetry"
    tdir.mkdir(parents=True)
    now_iso = datetime.now(timezone.utc).isoformat()
    (tdir / "2026-09-12.jsonl").write_text(f'{{"ts":"{now_iso}","gpu_temp_c":50}}\n')
    assert _telemetry.samples_since("1h", state_dir=tstate, tail=0) == []
    assert len(_telemetry.samples_since("1h", state_dir=tstate, tail=1)) == 1

    # L4: limits rejects negative / NaN values; models validates native_ctx & reserved aliases; desired coerces numeric argv
    monkeypatch.setenv("SERVEDECK_GPU_TOTAL_MIB", "-5")
    monkeypatch.setenv("SERVEDECK_OVERHEAD_GIB", "nan")
    _limits.reset()
    assert _limits._env_int("SERVEDECK_GPU_TOTAL_MIB", 0, minimum=1) == 0
    assert _limits._env_float("SERVEDECK_OVERHEAD_GIB", 4.7) == 4.7
    _limits.reset()

    for bad_cfg in (
        {"max_position_embeddings": True},
        {"max_position_embeddings": -10},
        {"max_position_embeddings": "bad"},
    ):
        monkeypatch.setattr(_discovery, "load_model_config", lambda repo, hub_dir=None, c=bad_cfg: c)
        with pytest.raises(_models.RegistryError):
            _models.native_ctx("org/alpha")

    bad_alias_toml = BASE_TOML.replace('aliases = ["alpha-alias"]', 'aliases = ["main"]')
    bad_path = tmp_path / "bad_models.toml"
    bad_path.write_text(bad_alias_toml, encoding="utf-8")
    with pytest.raises(_models.RegistryError):
        _models.load(bad_path)

    # L6: kvcalc falls back to torch_dtype when dtype absent; legacy_page.cache_flags normalizes ssm="auto"
    assert _kvcalc.kv_cache_dtype_bytes({"torch_dtype": "bfloat16"}, "auto") == 2.0
    fake_m = type("M", (), {"flags": ["--mamba-ssm-cache-dtype", "auto"]})()
    assert _legacy.cache_flags(fake_m)[1] is None  # type: ignore[arg-type]

    # M13: capacity.compute respects total_mib_basis and exits early on invalid/bool util
    mi = _capacity.ModelInputs(
        repo_id="org/alpha",
        backend="stock",
        model_max_ctx=32768,
        weights_gib=20.0,
        weights_source="measured",
        kv_kib_per_token=64.0,
        trust="measured",
        model_type="qwen3",
    )
    live_gpu = _capacity.LiveFacts(total_mib=102400, used_mib=6400)
    res_nan = _capacity.compute(mi, util=float("nan"), ctx=32768, max_num_seqs=1, live=live_gpu)
    assert res_nan.can_apply is False
    assert [f.code for f in res_nan.findings] == ["UTIL_OUT_OF_RANGE"]
    res_basis = _capacity.compute(mi, util=0.5, ctx=32768, max_num_seqs=1, live=live_gpu)
    assert res_basis.budget_gib == pytest.approx(50.0, rel=1e-3)

    # M16: disk_payload deduplicates shared repo_id across profiles
    dedup = _legacy.disk_payload([
        {"repo_id": "org/shared", "disk_bytes": 50_000, "disk_local_bytes": 50_000},
        {"repo_id": "org/shared", "disk_bytes": 50_000, "disk_local_bytes": 50_000},
        {"repo_id": "org/other", "disk_bytes": 10_000, "disk_local_bytes": 10_000},
    ])
    assert dedup["hub_bytes"] == 60_000
    assert dedup["hub_local_bytes"] == 60_000


# --------------------------------------------------------------------------- #
# M15 / M16 / M17 / H6 / H7 / H8: Frontend JS regressions via Node.js
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_frontend_app_js_fixes_via_node() -> None:
    app_js = REPO_ROOT / "servedeck" / "web" / "app.js"
    script = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");

function extractFn(name) {
  const re = new RegExp(`function\\s+${name}\\s*\\([^)]*\\)\\s*\\{`);
  const m = re.exec(src);
  if (!m) throw new Error("missing function " + name);
  let i = m.index + m[0].length - 1;
  let depth = 0;
  for (; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}") {
      depth--;
      if (depth === 0) return src.slice(m.index, i + 1);
    }
  }
  throw new Error("unterminated " + name);
}

const sandbox = {
  Math, Number, Object, Array, String, Boolean, JSON,
  sel: 1,
  MODELS: [
    { key: "alpha", repo_id: "org/main", backend: "stock", slot: "main", serving: true, util_pinned: 0.80, model_max_ctx: 32768 },
    { key: "res", repo_id: "org/res", backend: "stock", slot: "resident", serving: true, util_pinned: 0.05, model_max_ctx: 16384 },
  ],
  CTX_STEP: 4096,
  MIN_CTX: 8192,
};
vm.createContext(sandbox);
for (const fn of ["isSelectedMainServing", "ctxTop", "ctxRange"]) {
  vm.runInContext(extractFn(fn), sandbox);
}

// H6/H8: selecting a resident when main is serving returns false for isSelectedMainServing
if (sandbox.isSelectedMainServing() !== false) {
  throw new Error("expected resident not to match serving main");
}
sandbox.sel = 0;
if (sandbox.isSelectedMainServing() !== true) {
  throw new Error("expected live main model to match");
}

// M15: ctxTop / ctxRange do NOT clamp upward to 8192 when fit < 8192
const topVal = sandbox.ctxTop(4096);
if (topVal !== 4096) {
  throw new Error("expected ctxTop=4096, got " + topVal);
}
const range = sandbox.ctxRange(202752, 4096, 0);
if (range.max !== 4096 || range.min !== 4096) {
  throw new Error("expected ctxRange={min:4096,max:4096}, got " + JSON.stringify(range));
}

// EGM W2: off.max="0" must clamp input to 0 (never fallback to 160 via ||)
const offLineMatch = src.match(/const cap = off\.max !== "" && isFinite\(Number\(off\.max\)\) \? Math\.max\(0, Number\(off\.max\)\) : 160;/);
if (!offLineMatch) {
  throw new Error("missing zero-safe offload max cap parsing");
}
const capZero = (function(maxVal) {
  const off = { max: maxVal };
  return off.max !== "" && isFinite(Number(off.max)) ? Math.max(0, Number(off.max)) : 160;
})("0");
if (capZero !== 0) {
  throw new Error("expected capZero=0, got " + capZero);
}

// EGM W3: paintServingMeta renders reachable gateway origin/v1 over remote HTTPS, not https://remote:8001
const metaEl = { textContent: "", title: "", children: [], appendChild(c) { this.children.push(c); } };
const metaSandbox = {
  Math, Number, Object, Array, String, Boolean, JSON,
  $: (id) => (id === "sMeta" ? metaEl : null),
  document: {
    createElement: (tag) => ({
      tag,
      className: "",
      textContent: "",
      children: [],
      appendChild(c) { this.children.push(c); },
    }),
    createTextNode: (t) => ({ textContent: t }),
  },
  location: { hostname: "remote.example", protocol: "https:", origin: "https://remote.example" },
  lastState: {
    supervisor: { actual_state: "READY", max_model_len: 32768 },
    upstream: { up: true, port: 8001, max_model_len: 32768 },
    server_uptime_s: 120,
  },
  ctx: 32768,
  busyPhase: () => "",
  fmt: (n) => String(n),
  uptimeTxt: (s) => s + "s",
  resolutionNote: () => "",
};
vm.createContext(metaSandbox);
vm.runInContext(extractFn("paintServingMeta"), metaSandbox);
metaSandbox.paintServingMeta();
const rendered = metaEl.children.map((c) => c.children ? c.children.map((k) => k.textContent).join(" ") : c.textContent).join("|");
if (!rendered.includes("https://remote.example/v1") || rendered.includes("remote.example:8001")) {
  throw new Error("unexpected remote HTTPS serving meta: " + rendered);
}

// M15/M16/M17/C1 static behavioral contracts on app.js
for (const needle of [
  "X-Servedeck-CSRF",
  "/api/auth/session",
  "AbortController",
  "estSeq",
  "abortPending",
  "applyModelDefaults",
  "hist = [];",
]) {
  if (!src.includes(needle)) throw new Error("missing expected fix marker: " + needle);
}
console.log("NODE_FRONTEND_OK");
"""
    res = subprocess.run(
        ["node", "-e", script, str(app_js)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "NODE_FRONTEND_OK" in res.stdout


# --------------------------------------------------------------------------- #
# EGM Deep Review Rework Regressions (Blocker 1-2, Warning 1, Nit 1-2)
# --------------------------------------------------------------------------- #


def test_egm_b1_late_abort_cannot_stop_ready_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_runtime_probes(monkeypatch)
    cfg = _make_settings(tmp_path)
    reg = _models.load(cfg.models_path)
    rt = _app.build_runtime(cfg, registry=reg)

    stop_calls: list[str] = []
    captured_gen: list[int | None] = []
    monkeypatch.setattr(_units, "start_transient", lambda unit, argv, env, **kw: None)
    monkeypatch.setattr(_units, "gone", lambda unit, **kw: False)
    monkeypatch.setattr(
        _units,
        "stop",
        lambda unit, **kw: (stop_calls.append(unit), None)[1],
    )
    monkeypatch.setattr(_units, "journal_since", lambda unit, since, run=None: [])
    monkeypatch.setattr(_units, "journal_tail", lambda unit, n=40, run=None: [])

    class _FakeStream:
        def poll_lines(self, timeout_s: float = 0.0):
            return []

        def drain_remaining(self):
            return []

        def close(self):
            pass

    monkeypatch.setattr(_units, "journal_follow", lambda unit, since, spawn=None: _FakeStream())

    def _probe_ready(port: int, timeout_s: float = 1.0):
        captured_gen.append(rt.control.boot_generation("alpha"))
        return ["Alpha-Model"]

    rt.control._probe = _probe_ready
    res = rt.control.start("alpha", util=0.80)
    assert isinstance(res, _control.StartResult)
    assert res.ready is True and res.aborted is False
    assert captured_gen and captured_gen[0] is not None
    gen = captured_gen[0]

    # Generation is invalidated atomically on ready=True: late abort must NOT stop unit
    assert rt.control.boot_generation("alpha") is None
    assert "alpha" not in rt.control._aborted
    assert rt.control.abort("alpha", stop_unit=True, generation=gen) is False
    assert stop_calls == []

    # Mirror race: if abort(stop_unit=False) linearizes before finish(True),
    # start() honors the abort (ready=False, aborted=True) instead of reporting ready.
    stop_calls.clear()

    def _probe_raced_with_abort(port: int, timeout_s: float = 1.0):
        g = rt.control.boot_generation("alpha")
        assert g is not None
        assert rt.control.abort("alpha", stop_unit=False, generation=g) is True
        return ["Alpha-Model"]

    rt.control._probe = _probe_raced_with_abort
    res2 = rt.control.start("alpha", util=0.80)
    assert isinstance(res2, _control.StartResult)
    assert res2.ready is False and res2.aborted is True
    assert stop_calls == ["sd-test-alpha"]


def test_egm_b2_n1_n2_relogin_with_existing_session_and_index_csp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_runtime_probes(monkeypatch)
    token = "E" * 48
    cfg = _make_settings(tmp_path, token=token)
    app = _app.create_app(cfg, reconcile=False, poll=False)

    with TestClient(app, base_url="http://127.0.0.1:8010") as client:
        # Tab 1 JSON login -> acquires servedeck_session cookie
        r1 = client.post(
            "/api/auth/login",
            json={"token": token},
            headers={"Origin": "http://127.0.0.1:8010"},
        )
        assert r1.status_code == 200
        old_sid = client.cookies.get("servedeck_session")
        assert old_sid

        # Re-posting JSON /api/auth/login while carrying existing session cookie (no X-Servedeck-CSRF)
        # must succeed (200) and rotate/revoke the old session
        r2 = client.post(
            "/api/auth/login",
            json={"token": token},
            headers={"Origin": "http://127.0.0.1:8010"},
        )
        assert r2.status_code == 200
        new_sid = client.cookies.get("servedeck_session")
        assert new_sid and new_sid != old_sid
        assert app.state.rt.sessions.get(old_sid) is None

        # Tab 2 HTML form POST /api/auth/login while carrying existing session cookie (uses login CSRF cookie,
        # not X-Servedeck-CSRF header) must succeed with 303 redirect
        login_csrf = "L" * 32
        client.cookies.set("servedeck_login_csrf", login_csrf)
        r3 = client.post(
            "/api/auth/login",
            data={"token": token, "csrf_token": login_csrf},
            headers={"Origin": "http://127.0.0.1:8010"},
            follow_redirects=False,
        )
        assert r3.status_code == 303
        assert r3.headers["location"] == "/"

        # Nit 1: GET /index.html also carries _DASHBOARD_CSP
        r_idx = client.get("/index.html", headers={"Accept": "text/html"})
        assert r_idx.status_code == 200
        assert "content-security-policy" in r_idx.headers

        # Nit 2: logout clears __Host-servedeck_session with Secure=True even on HTTP
        sess_csrf = client.get("/api/auth/session").json()["csrf_token"]
        r_out = client.post(
            "/api/auth/logout",
            headers={
                "Origin": "http://127.0.0.1:8010",
                "X-Servedeck-CSRF": sess_csrf,
            },
        )
        assert r_out.status_code == 200
        host_del = [
            hdr for hdr in r_out.headers.get_list("set-cookie")
            if hdr.startswith("__Host-servedeck_session=")
        ]
        assert host_del and "Secure" in host_del[0]


def test_egm_w1_tier1_resolve_inputs_downgrades_trust_on_kv_fallback(tmp_path: Path) -> None:
    snap = tmp_path / "models--org--llama" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "num_hidden_layers": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "torch_dtype": "bfloat16",
                "max_position_embeddings": 32768,
            }
        ),
        encoding="utf-8",
    )
    (snap / "model.safetensors").write_bytes(b"\x00" * 1024)
    refs = tmp_path / "models--org--llama" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("rev1", encoding="utf-8")

    # Exact ctx observation has weights_gib but no kv_tokens/kv_gib -> kv falls back to kvcalc estimate
    obs = {
        "repo_id": "org/llama",
        "backend": "stock",
        "inputs": {"max_model_len": 32768, "util": 0.90, "kv_cache_dtype": "auto"},
        "measured": {"weights_gib": 20.0, "kv_tokens": None, "kv_gib": None, "overhead_gib": 4.5},
    }
    res = _discovery.resolve_inputs(
        "org/llama",
        util=0.90,
        ctx=32768,
        observations=[obs],
        hub_dir=tmp_path,
    )
    assert res.weights_source == "measured"
    assert res.kv_source == "estimated"
    assert res.trust == "estimated"


def test_linux_doctor_check_model_units_uses_default_runner_when_run_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """check_model_units(reg) with default run=None must call units.default_runner()
    (not a nonexistent _units._default_run attribute) so live `servedeck doctor`
    works on Linux."""
    cfg = _make_settings(tmp_path)
    reg = _models.load(cfg.models_path)
    seen_argvs: list[list[str]] = []

    def fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        seen_argvs.append(list(argv))
        return subprocess.CompletedProcess(
            args=list(argv),
            returncode=0,
            stdout="sd-test-alpha.service loaded active running Alpha\n",
            stderr="",
        )

    orig_default = _units.default_runner
    monkeypatch.setattr(_units, "default_runner", lambda timeout_s=10.0: fake_runner)
    rows = _doctor.check_model_units(reg, unit_prefix="sd-test-")
    assert seen_argvs and seen_argvs[0][0] == "systemctl"
    by_name = {r.name: r for r in rows}
    assert by_name["unit (sd-test-alpha)"].ok is True
    assert by_name["unit (sd-test-alpha)"].detail == "running"

    # Silent nonzero exit=1 with empty stdout+stderr (older systemd glob no-match) -> empty, not error
    empty_rc1 = lambda argv: subprocess.CompletedProcess(list(argv), 1, "", "")
    rows_empty = _doctor.check_model_units(reg, run=empty_rc1, unit_prefix="sd-test-")
    assert all(r.ok and r.detail == "not running" for r in rows_empty), rows_empty

    # Silent abnormal/signal nonzero exit (e.g. -9) -> fails closed
    sigkill_rc = lambda argv: subprocess.CompletedProcess(list(argv), -9, "", "")
    rows_sig = _doctor.check_model_units(reg, run=sigkill_rc, unit_prefix="sd-test-")
    assert len(rows_sig) == 1 and rows_sig[0].ok is False and "exit -9" in rows_sig[0].detail

    # Non-empty stderr nonzero exit -> reported as failure, not raised
    err_rc1 = lambda argv: subprocess.CompletedProcess(list(argv), 1, "", "Failed to connect to bus")
    rows_err = _doctor.check_model_units(reg, run=err_rc1, unit_prefix="sd-test-")
    assert len(rows_err) == 1 and rows_err[0].ok is False and "Failed to connect" in rows_err[0].detail

    # Leading bullet glyph (attached or space-separated) still parses unit name & failed state
    bullet_run = lambda argv: subprocess.CompletedProcess(
        list(argv), 0, "● sd-test-alpha.service loaded failed failed Alpha\n", ""
    )
    rows_bullet = _doctor.check_model_units(reg, run=bullet_run, unit_prefix="sd-test-")
    by_bullet = {r.name: r for r in rows_bullet}
    assert by_bullet["unit (sd-test-alpha)"].ok is False
    assert "failed" in by_bullet["unit (sd-test-alpha)"].detail

    # default_runner() wraps non-FileNotFoundError OSError (e.g. PermissionError) as UnitError
    def boom_run(*a: Any, **kw: Any) -> Any:
        raise PermissionError("permission denied")

    monkeypatch.setattr(_units, "default_runner", orig_default)
    monkeypatch.setattr(_units.subprocess, "run", boom_run)
    rows_perm = _doctor.check_model_units(reg, unit_prefix="sd-test-")
    assert len(rows_perm) == 1 and rows_perm[0].ok is False and "permission denied" in rows_perm[0].detail


def test_linux_browser_login_uses_same_origin_referrer_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chromium sends `Origin: null` on HTML `<form method=post>` when a document
    carries `Referrer-Policy: no-referrer`, causing `_same_origin_only` to reject
    every real browser sign-in with 403 cross_origin. `same-origin` preserves
    zero cross-origin referer leakage while keeping same-origin form POSTs working."""
    _mock_runtime_probes(monkeypatch)
    token = "S" * 48
    cfg = _make_settings(tmp_path, host="127.0.0.1", port=8010, token=token)
    app = _app.create_app(cfg, reconcile=False, poll=False)
    with TestClient(app, base_url="http://127.0.0.1:8010") as client:
        r_root = client.get("/", headers={"Accept": "text/html"})
        assert r_root.status_code == 401
        assert r_root.headers.get("referrer-policy") == "same-origin"
        r_login = client.get("/auth/login")
        assert r_login.status_code == 200
        assert r_login.headers.get("referrer-policy") == "same-origin"


def test_linux_discovery_resolve_inputs_type_hints_resolve() -> None:
    """resolve_inputs() type annotations must reference real symbols (`ModelEntry`,
    not undefined `DiscoveredModel`) so runtime introspection / type checking succeeds."""
    hints = typing.get_type_hints(_discovery.resolve_inputs)
    assert hints["discovered"] == (list[_discovery.ModelEntry] | None)


def test_linux_state_reflects_live_busy_and_refreshes_stale_post_mutation_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/api/state` and SSE initial frames must expose live `rt.busy` immediately
    after `_claim()`, on-demand `/api/state` refresh must broadcast `"state"` on
    `rt.hub` without regressing `rt.state_epoch`, and both early-abort and
    exception paths in `_run_mutation` must advance `completed_mutation_epoch`."""
    _mock_runtime_probes(monkeypatch)
    token = "T" * 48
    headers = {"Authorization": f"Bearer {token}"}

    # 1. `/api/state` and `_event_stream` initial frame overlay live `rt.busy`
    d1 = tmp_path / "c1"
    d1.mkdir()
    cfg1 = _make_settings(d1, host="127.0.0.1", port=8010, token=token)
    app1 = _app.create_app(cfg1, reconcile=False, poll=False)
    rt1 = app1.state.rt
    rt1.state = {"models": [{"key": "alpha", "live": True, "ready": True}], "busy": None}
    _app._claim(rt1, "stop", "alpha", "stop alpha")
    with TestClient(app1, base_url="http://127.0.0.1:8010") as client:
        resp = client.get("/api/state", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["busy"] == {"action": "stop", "key": "alpha", "label": "stop alpha"}

    # Verify `_event_stream` overlays live `rt.busy` on its initial state frame
    d1b = tmp_path / "c1b"
    d1b.mkdir()
    cfg1b = _make_settings(d1b, host="127.0.0.1", port=8010, token=token)
    app1b = _app.create_app(cfg1b, reconcile=False, poll=False)
    rt1b = app1b.state.rt
    rt1b.state = {"models": [{"key": "alpha", "live": True, "ready": True}], "busy": None}
    _app._claim(rt1b, "start", "alpha", "start alpha")

    class _FakeReq:
        async def is_disconnected(self) -> bool:
            return True

    async def _first_sse_frame() -> bytes:
        gen = _app._event_stream(rt1b, _FakeReq())  # type: ignore[arg-type]
        try:
            return await anext(gen)
        finally:
            await gen.aclose()

    frame = asyncio.run(_first_sse_frame()).decode("utf-8")
    assert '"action": "start"' in frame and '"key": "alpha"' in frame

    # 2. On-demand `/api/state` refresh installs fresh post-mutation state,
    # publishes `"state"` on `rt.hub` (so `_poll_loop` never suppresses SSE),
    # and never allows an older epoch to regress `rt.state_epoch`.
    d2 = tmp_path / "c2"
    d2.mkdir()
    cfg2 = _make_settings(d2, host="127.0.0.1", port=8010, token=token)
    app2 = _app.create_app(cfg2, reconcile=False, poll=False)
    rt2 = app2.state.rt
    rt2.state = {"models": [{"key": "alpha", "live": True, "ready": True}], "busy": None}
    rt2.state_epoch = 0
    rt2.mutation_epoch = 3
    rt2.completed_mutation_epoch = 3
    pub2: list[tuple[str, Any]] = []
    orig_pub2 = rt2.hub.publish
    rt2.hub.publish = lambda et, data: (pub2.append((et, data)), orig_pub2(et, data))[-1]  # type: ignore[method-assign]
    _app._claim(rt2, "start", "alpha", "start alpha")
    with TestClient(app2, base_url="http://127.0.0.1:8010") as client:
        resp2 = client.get("/api/state", headers=headers)
        assert resp2.status_code == 200
        doc2 = resp2.json()
        alpha_row = next(m for m in doc2["models"] if m["key"] == "alpha")
        assert alpha_row["live"] is False
        assert doc2["busy"] == {"action": "start", "key": "alpha", "label": "start alpha"}
    assert any(et == "state" for et, _ in pub2), "on-demand /api/state refresh must publish state to hub"
    # Monotonicity: an older epoch cannot overwrite a newer installed state_epoch
    assert rt2.state_epoch == 4
    installed_older = _app._install_state(rt2, {"models": [], "busy": None}, epoch_before=3)
    assert installed_older is False
    assert rt2.state_epoch == 4

    # 3. Early-abort AND exception paths in `_run_mutation` advance
    # `completed_mutation_epoch`, refresh routes, and publish a `"state"` frame.
    d3 = tmp_path / "c3"
    d3.mkdir()
    cfg3 = _make_settings(d3, host="127.0.0.1", port=8010, token=token)
    app3 = _app.create_app(cfg3, reconcile=False, poll=False)
    rt3 = app3.state.rt
    published: list[tuple[str, Any]] = []
    orig_pub3 = rt3.hub.publish
    rt3.hub.publish = lambda et, data: (published.append((et, data)), orig_pub3(et, data))[-1]  # type: ignore[method-assign]

    async def _run_early_abort_and_exception() -> None:
        mut_id = _app._claim(rt3, "start", "alpha", "start alpha")
        rt3.aborted_mutations.add(mut_id)
        await _app._run_mutation(
            rt3, "start alpha", lambda: None, action="start", key="alpha", mutation_id=mut_id
        )
        assert rt3.busy is None
        assert rt3.completed_mutation_epoch == rt3.mutation_epoch
        assert rt3.state_epoch == rt3.completed_mutation_epoch

        published.clear()
        refresh_calls: list[int] = []
        orig_refresh = rt3.routes.refresh
        rt3.routes.refresh = lambda: (refresh_calls.append(1), orig_refresh())[-1]  # type: ignore[method-assign]
        mut_err = _app._claim(rt3, "start", "alpha", "start alpha")

        def boom() -> None:
            raise RuntimeError("boom")

        await _app._run_mutation(
            rt3, "start alpha", boom, action="start", key="alpha", mutation_id=mut_err
        )
        assert refresh_calls == [1]
        assert rt3.busy is None
        assert rt3.completed_mutation_epoch == rt3.mutation_epoch
        assert rt3.state_epoch == rt3.completed_mutation_epoch
        assert any(et == "state" for et, _ in published)

    asyncio.run(_run_early_abort_and_exception())

    # 4. Cold-start retry loop in GET /api/state, 3-attempt fallback, live-busy
    # overlay inside `_install_state`, `api_server_adopt`, and `_reconcile_after_bind`.
    d4 = tmp_path / "c4"
    d4.mkdir()
    cfg4 = _make_settings(d4, host="127.0.0.1", port=8010, token=token)
    app4 = _app.create_app(cfg4, reconcile=False, poll=False)
    rt4 = app4.state.rt
    rt4.state = {}
    rt4.state_epoch = 0
    rt4.mutation_epoch = 0
    rt4.completed_mutation_epoch = 0
    orig_build = _app.build_state
    attempt = 0

    async def _racing_build(runtime: Any, **kw: Any) -> dict[str, Any]:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            # Mutation completes mid-build while rt.state is still empty!
            runtime.mutation_epoch = 3
            runtime.completed_mutation_epoch = 3
            return {"models": [{"key": "alpha", "live": True, "ready": True}], "busy": None}
        # Mutation 2 claims busy mid-build on attempt 2; _install_state must overlay live busy
        runtime.busy = {"action": "start", "key": "alpha", "label": "start alpha"}
        return {"models": [{"key": "alpha", "live": False, "ready": False}], "busy": None}

    monkeypatch.setattr(_app, "build_state", _racing_build)
    with TestClient(app4, base_url="http://127.0.0.1:8010") as client:
        r4 = client.get("/api/state", headers=headers)
        assert r4.status_code == 200
        d4_doc = r4.json()
        assert attempt == 2
        assert d4_doc["models"][0]["live"] is False
        assert d4_doc["busy"] == {"action": "start", "key": "alpha", "label": "start alpha"}
        assert rt4.state["busy"] == {"action": "start", "key": "alpha", "label": "start alpha"}
        assert rt4.state_epoch == 3

        # 3-attempt exhaustion returns fresh_fallback without regressing state_epoch
        rt4.busy = None
        rt4.mutation_epoch = 4
        rt4.completed_mutation_epoch = 4
        exhaust_calls = 0

        async def _always_raced(runtime: Any, **kw: Any) -> dict[str, Any]:
            nonlocal exhaust_calls
            exhaust_calls += 1
            runtime.mutation_epoch += 1
            runtime.completed_mutation_epoch = runtime.mutation_epoch
            return {"models": [{"key": "alpha", "live": False, "attempt": exhaust_calls}], "busy": None}

        monkeypatch.setattr(_app, "build_state", _always_raced)
        r4b = client.get("/api/state", headers=headers)
        assert r4b.status_code == 200
        assert exhaust_calls == 3
        assert r4b.json()["models"][0]["attempt"] == 3
        assert rt4.state_epoch == 3

        # Restore build_state and verify POST /api/server/adopt advances epochs
        monkeypatch.setattr(_app, "build_state", orig_build)
        rt4.control.adopt = lambda: _control.Adoption(adopted=(), unknown_units=())  # type: ignore[method-assign]
        before_adopt = rt4.completed_mutation_epoch
        r_ad = client.post("/api/server/adopt", headers=headers, json={})
        assert r_ad.status_code == 200
        assert rt4.completed_mutation_epoch > before_adopt
        assert rt4.state_epoch == rt4.completed_mutation_epoch

    # `_reconcile_after_bind` advances completed_mutation_epoch on completion
    d5 = tmp_path / "c5"
    d5.mkdir()
    cfg5 = _make_settings(d5, host="127.0.0.1", port=8010, token=token)
    app5 = _app.create_app(cfg5, reconcile=False, poll=False)
    rt5 = app5.state.rt
    rt5.control.reconcile = lambda want, **kw: _control.Reconciliation(  # type: ignore[method-assign]
        already_live=(), started=(), refused=(), booting=()
    )

    async def _probe_ok(*_a: Any, **_kw: Any) -> bool:
        return True

    monkeypatch.setattr(_app, "_own_port_answers", _probe_ok)
    asyncio.run(_app._reconcile_after_bind(rt5, interval_s=0.001, timeout_s=1.0))
    assert rt5.completed_mutation_epoch == rt5.mutation_epoch and rt5.completed_mutation_epoch > 0
