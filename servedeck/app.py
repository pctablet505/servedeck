"""The HTTP surface: one gateway, one control API, one page
(REDESIGN-2026-09-12.md §2.3, §2.5; P4).

This is a rewrite, not an edit. The file it replaces was 1,865 lines that
re-derived everything on every request: four ``/proc`` argv scans per
``/api/state``, a hand-rolled boot-phase machine, a 240-second request park, a
``catch_all`` that buffered every request body including megabyte images, and
a lifespan that started a model *before uvicorn had bound the port*. That last
one is not a stylistic complaint: on 2026-09-11 it launched the 27B seventy
times in nine minutes (REDESIGN §4 R4), because uvicorn runs the ASGI lifespan
before ``bind()``, the bind then failed against a hand-started copy, systemd
restarted the unit, and the whole thing went round again — each lap leaving a
real vLLM boot behind it.

So the shape of this file is dictated by four rules:

1. **Reconcile only after our own port answers.**  ``_reconcile_after_bind``
   polls ``/api/health`` on our own listen socket and only then calls
   ``control.reconcile``. If the bind never succeeds, nothing is ever started.
   ``tests/test_app.py::test_reconcile_waits_for_the_listen_port`` is the
   proof, and it is written against a fake control that records ordering.

2. **Nothing in a request handler shells out or blocks.**  ``systemctl``,
   ``journalctl`` and ``nvidia-smi`` are subprocesses; a coroutine that waits
   on one stops the whole server, including the gateway that is streaming a
   model's tokens. Every one of them runs in a worker thread
   (``asyncio.to_thread``), and the request path reads a snapshot.

3. **Mutations answer immediately and report over SSE.**  A start is minutes
   long. The POST returns 202 with the action it accepted; progress arrives on
   ``/api/events`` as it happens. A refusal that can be decided from the
   snapshot (unknown key, slot busy, already live) is answered synchronously
   with 404/409 and a typed reason, so a client never has to watch a stream to
   learn that its request was rejected.

4. **Shutdown closes every subscriber.**  The old app hung on
   ``TimeoutStopSec`` at every stop, because its SSE generators waited forever
   on a queue nothing would ever fill again. Here the hub hands each one a
   sentinel and the generators return.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import html
import inspect
import ipaddress
import json
import logging
import math
import os
import secrets
import socket
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)

from servedeck import control as _control
from servedeck import desired as _desired
from servedeck import discovery as _discovery
from servedeck import doctor as _doctor
from servedeck import gateway as _gateway
from servedeck import gpu as _gpu
from servedeck import legacy_page as _legacy
from servedeck import metrics as _metrics
from servedeck import models as _models
from servedeck import parallelism as _parallelism
from servedeck import routes as _routes
from servedeck import settings as _settings
from servedeck import telemetry as _telemetry
from servedeck import units as _units
from servedeck import wire as _wire
from servedeck import xid_watch as _xid_watch

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
#: The page lives INSIDE the package so it ships in the wheel.
WEB = HERE / "web"

#: How often the poller rebuilds ``/api/state``. Two seconds is the metrics
#: window the throughput figures are differenced over; polling faster would
#: divide counter deltas by a dt small enough for scheduling jitter to show up
#: as throughput noise.
POLL_INTERVAL_S = 2.0

#: SSE keepalive. Any comment frame will do; 15 s is short enough that a proxy
#: with a 30 s idle timeout never closes a connection that is merely quiet.
KEEPALIVE_S = 15.0

#: Per-subscriber queue depth. Drop-oldest on overflow: a slow page loses
#: history rather than stalling the poller that is trying to publish.
QUEUE_MAXSIZE = 256

#: The small-request size the headroom panel plans against.
SMALL_REQUEST_TOKENS = 4096

#: How long ``_reconcile_after_bind`` waits for our own port before giving up.
#: Generous: a cold page cache can make uvicorn's first bind slow. If it
#: expires, reconcile does not run — refusing to start models is the correct
#: failure for a dashboard that could not start itself.
BIND_WAIT_TIMEOUT_S = 60.0
BIND_POLL_INTERVAL_S = 0.25


# ==========================================================================
# SSE hub
# ==========================================================================


class _Subscriber:
    """One open ``GET /api/events`` connection."""

    __slots__ = ("queue", "dropped")

    def __init__(self) -> None:
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(QUEUE_MAXSIZE)
        self.dropped = 0

    def offer(self, event: dict[str, Any] | None) -> None:
        """Never blocks and never raises. A full queue loses its OLDEST event,
        which is what SSE ordering expects: the page is behind, and the newest
        state is the one worth having."""
        while True:
            try:
                self.queue.put_nowait(event)
                return
            except asyncio.QueueFull:
                with contextlib.suppress(asyncio.QueueEmpty):
                    self.queue.get_nowait()
                    self.dropped += 1


class Hub:
    """In-process pub/sub for ``/api/events``.

    Publishable from a worker thread — ``control.start`` runs in one and its
    progress callback fires there — by hopping to the hub's loop with
    ``call_soon_threadsafe``. ``asyncio.Queue`` is not thread-safe, and the
    failure that mistake produces is a lost event rather than an exception, so
    the hop is not optional.
    """

    def __init__(self) -> None:
        self._subs: set[_Subscriber] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self.closed = False
        #: Every notice published this session, newest last, capped. The page's
        #: Events panel renders the last 50 of these on load, so a page opened
        #: after a failure still shows the failure.
        self.notices: list[dict[str, Any]] = []

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> _Subscriber:
        sub = _Subscriber()
        self._subs.add(sub)
        return sub

    def unsubscribe(self, sub: _Subscriber) -> None:
        self._subs.discard(sub)

    @property
    def subscriber_count(self) -> int:
        return len(self._subs)

    def recent_notices(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.notices[-limit:])

    def publish(self, event_type: str, data: Any) -> None:
        """Fan ``data`` out to every subscriber. Safe from any thread."""
        event = {"type": event_type, "data": data, "ts": time.time()}
        if event_type == "notice":
            with self._lock:
                self.notices.append(event)
                del self.notices[:-200]
        loop = self._loop
        if loop is None:
            self._fanout(event)
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._fanout(event)
        else:
            with contextlib.suppress(RuntimeError):  # loop already closed
                loop.call_soon_threadsafe(self._fanout, event)

    def _fanout(self, event: dict[str, Any] | None) -> None:
        for sub in list(self._subs):
            sub.offer(event)

    def close(self) -> None:
        """Hand every subscriber the sentinel so its generator returns.

        This is the whole of the ``TimeoutStopSec`` fix. Without it each open
        page holds a coroutine parked on ``queue.get()`` that nothing will ever
        complete, uvicorn waits for them on shutdown, and systemd SIGKILLs the
        unit 15 seconds later — every single stop.
        """
        self.closed = True
        self._fanout(None)


# ==========================================================================
# Browser dashboard sessions (for Bearer-protected deployments)
# ==========================================================================

_SESSION_ABS_TTL_S = 8 * 3600.0
_SESSION_IDLE_TTL_S = 2 * 3600.0
_SESSION_MAX = 64
_LOGIN_WINDOW_S = 60.0
_LOGIN_MAX_FAILURES = 10
_LOGIN_MAX_BODY_BYTES = 8192
_SESSION_COOKIE_HTTP = "servedeck_session"
_SESSION_COOKIE_HTTPS = "__Host-servedeck_session"
_LOGIN_CSRF_COOKIE = "servedeck_login_csrf"


@dataclass
class _BrowserSession:
    csrf_token: str
    created_at: float
    last_seen: float


class _SessionStore:
    """In-memory bounded browser session store with absolute/idle TTL and
    per-client failed-login rate limiting. Never persists tokens to disk."""

    def __init__(
        self,
        *,
        abs_ttl_s: float = _SESSION_ABS_TTL_S,
        idle_ttl_s: float = _SESSION_IDLE_TTL_S,
        max_sessions: int = _SESSION_MAX,
    ) -> None:
        self._abs_ttl_s = abs_ttl_s
        self._idle_ttl_s = idle_ttl_s
        self._max_sessions = max_sessions
        self._sessions: dict[str, _BrowserSession] = {}
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _digest(raw_sid: str) -> str:
        return hashlib.sha256(raw_sid.encode("utf-8")).hexdigest()

    def _prune_locked(self, now: float) -> None:
        expired = [
            key
            for key, sess in self._sessions.items()
            if (now - sess.created_at) >= self._abs_ttl_s
            or (now - sess.last_seen) >= self._idle_ttl_s
        ]
        for key in expired:
            self._sessions.pop(key, None)

    def create(self) -> tuple[str, _BrowserSession]:
        now = time.monotonic()
        raw_sid = secrets.token_urlsafe(32)
        sess = _BrowserSession(
            csrf_token=secrets.token_urlsafe(32),
            created_at=now,
            last_seen=now,
        )
        with self._lock:
            self._prune_locked(now)
            while len(self._sessions) >= self._max_sessions:
                oldest_key = min(self._sessions, key=lambda k: self._sessions[k].last_seen)
                self._sessions.pop(oldest_key, None)
            self._sessions[self._digest(raw_sid)] = sess
        return raw_sid, sess

    def get(self, raw_sid: str | None) -> _BrowserSession | None:
        if not raw_sid or len(raw_sid) > 256:
            return None
        now = time.monotonic()
        digest = self._digest(raw_sid)
        with self._lock:
            self._prune_locked(now)
            sess = self._sessions.get(digest)
            if sess is None:
                return None
            sess.last_seen = now
            return sess

    def revoke(self, raw_sid: str | None) -> None:
        if not raw_sid:
            return
        with self._lock:
            self._sessions.pop(self._digest(raw_sid), None)

    def is_rate_limited(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - _LOGIN_WINDOW_S
        with self._lock:
            bucket = [ts for ts in self._failures.get(client_key, ()) if ts > cutoff]
            if bucket:
                self._failures[client_key] = bucket
            else:
                self._failures.pop(client_key, None)
            return len(bucket) >= _LOGIN_MAX_FAILURES

    def record_failure(self, client_key: str) -> None:
        now = time.monotonic()
        cutoff = now - _LOGIN_WINDOW_S
        with self._lock:
            if len(self._failures) >= 1024:
                for k in list(self._failures):
                    kept = [ts for ts in self._failures[k] if ts > cutoff]
                    if kept:
                        self._failures[k] = kept
                    else:
                        self._failures.pop(k, None)
                if len(self._failures) >= 1024:
                    self._failures.clear()
            bucket = [ts for ts in self._failures.get(client_key, ()) if ts > cutoff]
            bucket.append(now)
            self._failures[client_key] = bucket

    def clear_failures(self, client_key: str) -> None:
        with self._lock:
            self._failures.pop(client_key, None)


# ==========================================================================
# Runtime
# ==========================================================================


@dataclass
class Runtime:
    """Everything a request handler needs, assembled once by the lifespan."""

    settings: _settings.Settings
    registry: _models.Registry
    control: Any
    routes: _routes.RegistryRoutes
    hub: Hub
    client: httpx.AsyncClient
    #: key -> ModelSpecAdapter, built once at load. Empty when a test injects
    #: its own control and never needed the adapters.
    specs: dict[str, Any] = field(default_factory=dict)
    #: key -> MetricsPoller. One per model, kept across polls because the
    #: throughput figures are counter deltas and a fresh poller has no baseline.
    pollers: dict[str, _metrics.MetricsPoller] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    #: (unit, pid) -> unit start time (epoch seconds). systemd's
    #: ExecMainStartTimestamp is one more `systemctl show` per unit per poll
    #: and it cannot change while the pid does not, so it is asked for once.
    _uptime_cache: dict[tuple[str, int], float] = field(default_factory=dict)
    #: Serialises mutations. Two concurrent switches would each stop what the
    #: other started; one lock makes "the main slot is exclusive" true of the
    #: API and not only of the GPU.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    #: The mutation in flight, as ``{"action", "key", "label"}``, or None.
    #: A dict rather than the label string alone: the page needs to know WHICH
    #: model is booting so it can put the progress line on the right row, and
    #: parsing that back out of "start flashnext" would be a client reading
    #: English.
    busy: dict[str, str] | None = None
    reconcile_enabled: bool = True
    reconcile_pending: bool = False
    #: True once `_reconcile_after_bind` timed out without winning our own port,
    #: preventing `_recover_desired` from launching models on a rival's box (R4).
    bind_failed: bool = False
    #: Incremented on every mutation start and completion so a background poll
    #: that started before a mutation cannot overwrite fresher liveness/state.
    mutation_epoch: int = 0
    #: Epoch recorded whenever a mutation completes (including early abort or
    #: exception); GET /api/state refreshes on demand if state_epoch lags it.
    completed_mutation_epoch: int = 0
    #: Mutation epoch at which `rt.state` was most recently built.
    state_epoch: int = 0
    _state_refresh_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    #: Monotonic id for each claimed mutation, plus any ids aborted before their
    #: worker thread even entered Control.start().
    active_mutation_id: int = 0
    aborted_mutations: set[int] = field(default_factory=set)
    sessions: _SessionStore = field(default_factory=_SessionStore)
    first_state: asyncio.Event = field(default_factory=asyncio.Event)
    #: A nonce this process invents at startup and echoes from /api/health.
    #: ``_reconcile_after_bind`` requires it back before it will start a model.
    #:
    #: A 200 alone does not prove we won the port: on 2026-09-11 a
    #: hand-started copy of servedeck held :8010, and it answers /api/health
    #: with 200 too. Believing that answer is precisely what turned one lost
    #: bind into 70 real vLLM launches (REDESIGN §4 R4) — the losing process
    #: concluded it was listening and reconciled. The nonce makes "is that me"
    #: answerable instead of assumed.
    instance_id: str = field(default_factory=lambda: secrets.token_hex(8))
    #: key -> (attempts_made, last_attempt_monotonic). What the poll's
    #: desired-vs-live check has already tried, so a model that cannot boot is
    #: retried a few times and then left alone with a notice, rather than
    #: relaunched every two seconds forever.
    recovery: dict[str, tuple[int, float]] = field(default_factory=dict)
    #: Boot progress folded into the phase bar the page draws (legacy_page).
    boot: _legacy.BootTracker = field(default_factory=_legacy.BootTracker)

    def poller_for(self, key: str, port: int) -> _metrics.MetricsPoller:
        base = f"http://127.0.0.1:{port}"
        existing = self.pollers.get(key)
        if existing is None or existing.base_url != base:
            existing = _metrics.MetricsPoller(base)
            self.pollers[key] = existing
        return existing


# --------------------------------------------------------------------------
# Blocking helpers — every one of these runs in a worker thread
# --------------------------------------------------------------------------


def _unit_started_at(rt: Runtime, unit: str, pid: int) -> float | None:
    """Epoch seconds the unit's main process started, or None.

    ``ExecMainStartTimestamp`` is a localised human string
    (``Fri 2026-09-12 13:49:02 IST``); the numeric companion is asked for
    instead, because parsing a timezone abbreviation is a locale bug waiting
    to happen and systemd already publishes the microseconds.
    """
    if pid <= 0:
        return None
    hit = rt._uptime_cache.get((unit, pid))
    if hit is not None:
        return hit
    try:
        props = _units.properties(unit, ("ExecMainStartTimestampMonotonic",))
    except _units.UnitError:
        return None
    raw = props.get("ExecMainStartTimestampMonotonic", "")
    try:
        monotonic_us = int(raw)
    except ValueError:
        return None
    if monotonic_us <= 0:
        return None
    # systemd's monotonic clock is CLOCK_MONOTONIC, the same one
    # time.monotonic() reads, so the conversion needs no boot time.
    started = time.time() - (time.monotonic() - monotonic_us / 1_000_000)
    rt._uptime_cache[(unit, pid)] = started
    return started


def _collect_facts(rt: Runtime) -> dict[str, Any]:
    """The blocking half of a state build: systemd, nvidia-smi, desired state."""
    # A crashed unit is restarted by systemd (Restart=on-failure) without
    # passing through control.start, so the reaper also runs here, every poll:
    # a buffer the dead engine left in /dev/shm is gone seconds later, long
    # before the restarted engine allocates its own.
    reap = getattr(rt.control, "reap_offload", None)
    if callable(reap):
        try:
            for path, size in reap():
                rt.hub.publish("notice", {
                    "level": "warn", "reason": "offload_reaped",
                    "message": f"freed {size / 2**30:.1f} GiB of host RAM: {path} was left "
                               "behind by a vLLM engine that did not shut down cleanly",
                })
        except Exception:  # noqa: BLE001 - the reaper must never break the poll
            log.exception("offload reaper failed")
    live = rt.routes.fetch_live()
    uptimes: dict[str, float | None] = {}
    for key, view in live.items():
        started = _unit_started_at(rt, view.unit, view.pid)
        uptimes[key] = None if started is None else max(0.0, time.time() - started)
    return {
        "live": live,
        "uptimes": uptimes,
        "gpu": {"total_mib": _gpu.total_mib(), "free_mib": _gpu.free_mib()},
        "desired": _desired.load(rt.settings.desired_path),
    }


def _headroom(
    *,
    main_key: str | None,
    main_id: str | None,
    snapshot: dict[str, Any] | None,
    full_ctx: int,
    free_mib: int | None,
    max_num_seqs: int | None = None,
) -> dict[str, Any]:
    """How much more work the running engine can take on.

    The pool is ``vllm:cache_config_info``'s ``kv_cache_size_tokens`` — the
    engine's own resolved KV capacity, the same number its boot log prints as
    "GPU KV cache size". That is a measurement, and the panel says so. When it
    is absent the answer is "unknown" with a reason, never an estimate: an
    estimated capacity presented beside a measured one is indistinguishable
    from it on screen, and acting on the wrong one over-subscribes the engine.

    All the arithmetic is ``parallelism``'s, called here — the page does no
    capacity maths of its own (REDESIGN §2.5).
    """
    base: dict[str, Any] = {
        "free_mib": free_mib,
        "model": main_id,
        "key": main_key,
        "full_ctx": full_ctx or None,
        "pool_tokens": None,
        "full_context_requests": None,
        "small_request_tokens": SMALL_REQUEST_TOKENS,
        "small_requests": None,
        "fixed_cost_tokens": _parallelism.FIXED_COST_TOKENS,
        "headroom_fraction": _parallelism.HEADROOM,
        "source": None,
        "unavailable": None,
        "note": None,
        # Present on EVERY branch, null when unknown. A key that only appears
        # in the available case makes the document's shape depend on its
        # content: a client (or a contract test) reading the unavailable branch
        # concludes these are never sent, and a renderer written against the
        # available branch throws on the other one.
        "full_cost_tokens": None,
        "small_cost_tokens": None,
        "mixed": None,
        "mixed_rows": None,
    }
    if main_key is None:
        base["unavailable"] = "no model holds the main slot"
        return base
    pool = (snapshot or {}).get("kv_cache_size_tokens")
    if not pool:
        base["unavailable"] = (
            "the engine has not reported vllm:cache_config_info yet, so its KV "
            "pool size is unknown"
        )
        return base
    if not full_ctx:
        base["unavailable"] = (
            "the model's context length is unknown (ctx = \"native\" and the "
            "checkpoint is not in the local hub cache)"
        )
        return base
    effective_seqs = max_num_seqs if max_num_seqs is not None else (snapshot or {}).get("max_num_seqs")
    full = _parallelism.recommend(
        pool_tokens=int(pool),
        prompt_tokens=full_ctx,
        basis="full context",
        max_num_seqs=max_num_seqs,
    )
    small = _parallelism.recommend(
        pool_tokens=int(pool),
        prompt_tokens=SMALL_REQUEST_TOKENS,
        basis=f"{SMALL_REQUEST_TOKENS}-token request",
        max_num_seqs=max_num_seqs,
    )
    # The two figures above are ALTERNATIVES — each is what the whole pool
    # holds of one request shape. Printing them as "1 + 12" claimed a mix
    # that the same cost model forbids, so the honest mixed answer comes from
    # the module that actually shares the pool between shapes.
    mixed = _parallelism.mixed_capacity(
        pool_tokens=int(pool),
        full_ctx=full_ctx,
        sizes={"small": (float(SMALL_REQUEST_TOKENS), True)},
        max_num_seqs=effective_seqs,
    )
    beside = {big: row.get("small", 0) for big, row in mixed.rows}
    base.update(
        pool_tokens=int(pool),
        full_context_requests=full.n,
        full_cost_tokens=full.cost_tokens,
        small_requests=small.n,
        small_cost_tokens=small.cost_tokens,
        mixed=_mixed_sentence(beside, full_ctx),
        mixed_rows=beside,
        source="measured from the running engine",
        note=_parallelism.calibration_note(main_id),
    )
    return base


def _mixed_sentence(beside: dict[int, int], full_ctx: int) -> str | None:
    """"one full-context request leaves room for N small ones" — the figure
    the two headline numbers cannot be added into."""
    if not beside:
        return None
    parts = [
        f"{big} full-context + {small} of {SMALL_REQUEST_TOKENS:,}"
        for big, small in sorted(beside.items())
    ]
    return "; ".join(parts)


async def build_state(rt: Runtime, *, commit_live: bool = True) -> dict[str, Any]:
    """The one JSON document the page renders from.

    Every field is either a registry fact, a systemd fact, or a number the
    running engine published about itself. Nothing here is estimated, and
    nothing is computed twice: ``/api/state`` is the only shape, and the page
    has no second source to disagree with it.
    """
    epoch_before = rt.mutation_epoch
    facts = await asyncio.to_thread(_collect_facts, rt)
    live: dict[str, _routes.LiveView] = facts["live"]
    if commit_live and epoch_before == rt.mutation_epoch:
        rt.routes.install_snapshot(live)
    desired: _desired.Desired = facts["desired"]

    model_rows: list[dict[str, Any]] = []
    main_key: str | None = None
    main_id: str | None = None
    main_ctx = 0
    main_snapshot: dict[str, Any] | None = None

    for key, model in rt.registry.models.items():
        view = live.get(key)
        ctx = rt.routes.ctx_for(model)
        row: dict[str, Any] = {
            "key": key,
            "id": model.id,
            "aliases": list(model.aliases),
            "presets": list(model.presets),
            "slot": model.slot,
            "port": model.port,
            "ctx": ctx or None,
            "ctx_error": rt.routes.ctx_error(key),
            "build": model.build,
            "repo": model.repo,
            "vram_mib": model.vram_mib,
            "live": view is not None,
            "ready": bool(view and view.ready),
            "unit": view.unit if view else f"{rt.settings.unit_prefix}{key}",
            "unit_state": view.unit_state if view else "not started",
            "restarts": view.restarts if view else 0,
            "pid": view.pid if view else 0,
            "uptime_s": facts["uptimes"].get(key),
            "metrics": None,
        }
        if view is not None and view.ready:
            poller = rt.poller_for(key, model.port)
            # The request-size histogram's open-ended top bucket is drawn up
            # to the engine's own --max-model-len; without a ceiling the page
            # cannot place a 129k-token request. v1 set this every poll too.
            poller.ceiling_tokens = ctx or None
            snapshot = await poller.scrape(rt.client)
            payload = snapshot.to_dict()
            row["metrics"] = {
                "reachable": payload["reachable"],
                "running": payload["running"],
                "waiting": payload["waiting"],
                "kv_usage_perc": payload["kv_usage_perc"],
                "gen_tok_s": payload["gen_tok_s"],
                "gen_tok_s_avg": payload["gen_tok_s_avg"],
                "gen_state": payload["gen_state"],
                "kv_cache_size_tokens": payload["kv_cache_size_tokens"],
                "error": payload["error"],
            }
            if model.slot == "main":
                main_snapshot = payload
        if model.slot == "main" and view is not None:
            main_key, main_id, main_ctx = key, model.id, ctx
        model_rows.append(row)

    unknown_units = [
        {"key": view.key, "unit": view.unit, "unit_state": view.unit_state}
        for view in live.values()
        if view.unknown
    ]

    main_seqs: int | None = None
    if main_key and main_key in rt.registry.models:
        main_view = live.get(main_key)
        main_argv = _legacy.cmdline_of(main_view.pid) if (main_view and main_view.pid) else []
        main_seqs = _legacy.int_flag(main_argv, "--max-num-seqs") or _legacy._registry_flag_int(
            rt.registry.models[main_key], "--max-num-seqs"
        )

    state = {
        "generated_at": time.time(),
        "gateway_url": rt.settings.gateway_url,
        "unit_prefix": rt.settings.unit_prefix,
        "gpu": facts["gpu"],
        "desired": {"main": desired.main, "residents": list(desired.residents)},
        "busy": rt.busy,
        "models": model_rows,
        "unknown_units": unknown_units,
        "headroom": _headroom(
            main_key=main_key,
            main_id=main_id,
            snapshot=main_snapshot,
            full_ctx=main_ctx,
            free_mib=facts["gpu"]["free_mib"],
            max_num_seqs=main_seqs,
        ),
    }
    # The v1 page's blocks, ADDED to the document (legacy_page): upstream,
    # vllm, sizing, boot, supervisor, config, gpu_v1, uptimes.
    try:
        state.update(
            await asyncio.to_thread(
                _legacy.augment_state,
                registry=rt.registry,
                state=state,
                boot=rt.boot,
                busy=rt.busy,
                main_key=main_key,
                main_ctx=main_ctx,
                main_snapshot=main_snapshot,
                desired_main=desired.main,
                uptimes=facts["uptimes"],
            )
        )
    except Exception:  # noqa: BLE001 - the v1 blocks must not take the v2 state down
        log.exception("legacy state blocks failed")
    return state


def _state_changed(old: dict[str, Any], new: dict[str, Any]) -> bool:
    """Is this state worth an SSE frame?

    ``generated_at`` and the throughput figures change on every poll; pushing
    on those would make "on change" mean "every two seconds" and the page would
    re-render continuously. Compare the document with the perpetually-moving
    parts removed.
    """
    return _comparable(old) != _comparable(new)


_VOLATILE_METRIC_KEYS = frozenset({
    "gen_tok_s",
    "gen_tok_s_avg",
    "gen_tok_s_last",
    "gen_last_age_s",
    "gen_requests",
    "gen_reason",
    "gen_state",
    "gen_stats",
    "prefill_tok_s",
    "prefill_tok_s_avg",
    "prefill_tok_s_last",
    "prefill_last_age_s",
    "prefill_requests",
    "prefill_reason",
    "prefill_state",
    "ttft_s",
    "ttft_s_avg",
    "ttft_s_last",
    "ttft_last_age_s",
    "ttft_requests",
    "ttft_reason",
    "ttft_state",
    "kv_usage_perc",
    "avg_prompt_tokens",
    "prompt_token_count",
    "prompt_stats",
    "requests_succeeded",
    "prefix_hit_rate",
    "prefix_hit_rate_gpu",
    "prefix_hit_rate_cpu",
    "tokens",
})
_VOLATILE_VLLM_KEYS = _VOLATILE_METRIC_KEYS | frozenset({
    "hist",
    "prompt_tok_s",
    "prompt_tokens_total",
    "gen_tokens_total",
    "prefix_hits",
    "prefix_queries",
    "requests_success",
    "tpot_ms",
})


def _comparable(doc: dict[str, Any]) -> str:
    stripped = dict(doc)
    stripped.pop("generated_at", None)
    stripped.pop("uptime_s", None)
    stripped.pop("server_uptime_s", None)
    gpu = stripped.get("gpu")
    if isinstance(gpu, dict):
        stripped["gpu"] = {"total_mib": gpu.get("total_mib")}
    gpu_v1 = stripped.get("gpu_v1")
    if isinstance(gpu_v1, dict):
        stripped["gpu_v1"] = {
            "ok": gpu_v1.get("ok"),
            "name": gpu_v1.get("name"),
            "mem_total_mib": gpu_v1.get("mem_total_mib"),
            "error": gpu_v1.get("error"),
        }
    vllm = stripped.get("vllm")
    if isinstance(vllm, dict):
        stripped["vllm"] = {k: v for k, v in vllm.items() if k not in _VOLATILE_VLLM_KEYS}
    boot = stripped.get("boot")
    if isinstance(boot, dict):
        stripped["boot"] = {k: v for k, v in boot.items() if k != "elapsed_s"}
    headroom = stripped.get("headroom")
    if isinstance(headroom, dict):
        stripped["headroom"] = {k: v for k, v in headroom.items() if k != "free_mib"}
    rows = []
    for row in stripped.get("models") or []:
        row = dict(row)
        row.pop("uptime_s", None)
        met = row.get("metrics")
        if isinstance(met, dict):
            row["metrics"] = {k: v for k, v in met.items() if k not in _VOLATILE_METRIC_KEYS}
        rows.append(row)
    stripped["models"] = rows
    return json.dumps(stripped, sort_keys=True, default=str)


# ==========================================================================
# Background tasks
# ==========================================================================


def _install_state(
    rt: Runtime,
    fresh: dict[str, Any],
    epoch_before: int,
    *,
    always_publish: bool = False,
) -> bool:
    """Atomically install ``fresh`` into ``rt.state`` when ``epoch_before`` is
    at least as new as both the latest completed mutation and the currently
    installed state. Overlays live ``rt.busy`` and publishes an SSE ``state``
    frame whenever the comparable state changed so on-demand ``/api/state``
    refreshes never suppress ``_poll_loop``'s broadcast."""
    min_epoch = max(rt.completed_mutation_epoch, rt.state_epoch)
    if epoch_before < min_epoch:
        return False
    if fresh.get("busy") != rt.busy:
        fresh = {**fresh, "busy": rt.busy}
    prev = rt.state
    changed = always_publish or not prev or _state_changed(prev, fresh)
    rt.state = fresh
    rt.state_epoch = epoch_before
    rt.first_state.set()
    if changed:
        rt.hub.publish("state", fresh)
    return True


async def _poll_loop(rt: Runtime) -> None:
    """Rebuild ``/api/state`` on a timer and publish it when it changes."""
    while True:
        epoch_before = rt.mutation_epoch
        try:
            state = await build_state(rt)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a bad poll must not end the poller
            log.exception("state poll failed")
            await asyncio.sleep(POLL_INTERVAL_S)
            continue
        if (epoch_before == rt.mutation_epoch or not rt.state) and _install_state(
            rt, state, epoch_before
        ):
            # v1's page paints the live strip from this every poll, changed or not.
            rt.hub.publish("telemetry", _legacy.telemetry_payload(rt.state))
        _recover_desired(rt)
        await asyncio.sleep(POLL_INTERVAL_S)


#: How many times the poll will relaunch a model that is wanted but absent
#: before it stops and leaves the notice standing. Three, because the failure
#: this exists for is a transient one (an Xid fault, a driver hiccup); a model
#: that cannot boot at all must not be launched every two seconds forever.
RECOVERY_ATTEMPTS = 3
#: Minimum gap between those attempts.
RECOVERY_BACKOFF_S = 60.0


def _recover_desired(rt: Runtime) -> None:
    """Relaunch a model that desired state names but nothing is running.

    This is the gap systemd cannot close. When vLLM's engine dies the process
    exits 0, and even with ``Restart=always`` systemd gives up after
    ``StartLimitBurst`` attempts — at which point ``--collect`` removes the
    unit, so ``systemctl show`` reports an unknown unit's defaults and a
    crashed model becomes indistinguishable from one nobody wanted. Reconcile
    runs once, at startup, so nothing looked again: on this card, which has a
    documented Xid history, one persistent fault meant the box served nothing
    until somebody noticed.
    """
    if not rt.reconcile_enabled or rt.busy is not None or rt.reconcile_pending or rt.bind_failed:  # --no-reconcile, mutation/reconcile in flight, or lost bind
        return
    try:
        want = _desired.load(rt.settings.desired_path)
    except Exception:  # noqa: BLE001 - never break the poll over this
        log.exception("desired state could not be read for the recovery check")
        return
    live = rt.routes.live()
    now = time.monotonic()
    for key in [*want.residents, *([want.main] if want.main else [])]:
        if key in live:
            rt.recovery.pop(key, None)  # it is up: forget the attempts
            continue
        if key not in rt.registry.models:
            continue
        attempts, last = rt.recovery.get(key, (0, 0.0))
        if attempts >= RECOVERY_ATTEMPTS:
            continue
        if last and now - last < RECOVERY_BACKOFF_S:
            continue
        rt.recovery[key] = (attempts + 1, now)
        left = RECOVERY_ATTEMPTS - attempts - 1
        log.warning(
            "%s is wanted but not running; relaunching (attempt %d of %d)",
            key, attempts + 1, RECOVERY_ATTEMPTS,
        )
        rt.hub.publish("notice", {
            "level": "warn", "reason": "recovering", "key": key,
            "message": (
                f"{key} is wanted but nothing is running it — its engine died or its unit "
                f"was collected. Relaunching (attempt {attempts + 1} of {RECOVERY_ATTEMPTS}"
                + (f", {left} left after this)" if left else ", the last one)")
            ),
        })
        _claim(rt, "start", key, f"recover {key}")
        # The settings the operator last applied, exactly as control.reconcile
        # replays them. Recovery is the SAME condition reconcile handles --
        # "desired names it, nothing is running it" -- and until 2026-09-18 it
        # was the one path that answered by discarding them: start() with no
        # util recomputes it from free VRAM, which on a card this recovery just
        # emptied is 0.98, the value with the OOM-under-concurrency history.
        # Seen live: an operator restart at util 0.97 / 1 seq / 20 GiB offload
        # came back from a recovery lap as 0.98 / 16 / 40, and because that
        # launch requested nothing, start() did not record it either -- so
        # desired state still read 0.97 while the card ran 0.98.
        stored = want.launch_for(key)

        def _recover_work(k: str = key, s: _desired.Launch = stored) -> Any:
            return rt.control.start(
                k,
                on_progress=_progress_publisher(rt.hub, k, rt.boot),
                util=s.util,
                argv_overrides=s.argv or None,
            )

        asyncio.create_task(
            _run_mutation(
                rt,
                f"recover {key}",
                _recover_work,
                action="start",
                key=key,
            )
        )
        return  # one at a time; the next poll takes the next model


async def _own_port_answers(
    client: httpx.AsyncClient,
    url: str,
    instance_id: str,
    headers: Mapping[str, str] | None = None,
) -> bool:
    """Is the thing answering ``url`` THIS process?

    Three distinct answers collapse into False, and all three mean "do not
    start a model yet":

    * nothing is listening (the normal case, for the first few hundred ms);
    * something is listening but is not a servedeck (a 404, a 503);
    * something is listening and IS a servedeck — just not us.

    The third is the one that mattered: a hand-started copy held :8010 on
    2026-09-11 and answers ``/api/health`` with a perfectly good 200. A check
    on the status code alone cannot see the difference, so the process that
    LOST the bind reconciled anyway and launched the 27B on every restart.
    """
    try:
        response = await client.get(url, headers=headers, timeout=2.0)
    except Exception:  # noqa: BLE001 - not listening yet is the expected case
        return False
    if response.status_code != 200:
        return False
    try:
        payload = response.json()
    except ValueError:
        return False
    return isinstance(payload, dict) and payload.get("instance") == instance_id


async def _reconcile_after_bind(
    rt: Runtime,
    *,
    timeout_s: float = BIND_WAIT_TIMEOUT_S,
    interval_s: float = BIND_POLL_INTERVAL_S,
) -> Any:
    """Wait for **our own** listen port to answer, then reconcile.

    The rule this enforces, stated as a sequence: no model is started until
    servedeck has demonstrably won the race for :8010. uvicorn runs the ASGI
    lifespan *before* it binds, so a reconcile called from the lifespan runs
    even in the process that is about to exit with "address already in use" —
    and under ``Restart=on-failure`` that turns one lost race into an
    unbounded boot loop with a real vLLM launch on every lap (REDESIGN §4 R4,
    measured: 70 launches in 9 minutes on 2026-09-11).

    Returns the Reconciliation, or None if the port never answered.
    """
    try:
        deadline = time.monotonic() + timeout_s
        auth_headers = (
            {"Authorization": f"Bearer {rt.settings.api_token.decode('ascii')}"}
            if rt.settings.api_token is not None
            else None
        )
        while time.monotonic() < deadline:
            if await _own_port_answers(
                rt.client, rt.settings.health_url, rt.instance_id, headers=auth_headers
            ):
                break
            await asyncio.sleep(interval_s)
        else:
            rt.bind_failed = True
            rt.hub.publish(
                "notice",
                {
                    "level": "error",
                    "reason": "bind_timeout",
                    "message": (
                        f"{rt.settings.base_url} did not answer as THIS process within "
                        f"{timeout_s:.0f}s; not reconciling. Either the bind failed, or "
                        "another servedeck is holding the port."
                    ),
                },
            )
            return None

        async with rt.lock:
            rt.mutation_epoch += 1
            rt.active_mutation_id += 1
            mut_id = rt.active_mutation_id
            rt.busy = {"action": "reconcile", "key": "", "label": "reconcile"}
            try:
                want = await asyncio.to_thread(_desired.load, rt.settings.desired_path)
                active_key = [want.main or (want.residents[0] if want.residents else "reconcile")]
                rt.busy = {"action": "reconcile", "key": active_key[0], "label": "reconcile"}
                rt.hub.publish(
                    "notice",
                    {
                        "level": "info",
                        "reason": "reconciling",
                        "message": f"listening on {rt.settings.base_url}; reconciling desired state",
                        "desired": {"main": want.main, "residents": list(want.residents)},
                    },
                )
                if mut_id in rt.aborted_mutations:
                    rt.aborted_mutations.discard(mut_id)
                    return None

                def _on_model_start(model_key: str) -> None:
                    active_key[0] = model_key
                    rt.busy = {
                        "action": "reconcile",
                        "key": model_key,
                        "label": f"reconcile {model_key}",
                    }

                def _reconcile_progress(event: Any) -> None:
                    k = active_key[0]
                    rt.boot.record(k, event.kind, event.marker_index, event.elapsed_s, getattr(event, "text", ""))
                    rt.hub.publish(
                        "progress",
                        {
                            "key": k,
                            "kind": event.kind,
                            "text": event.text,
                            "marker_index": event.marker_index,
                            "elapsed_s": round(event.elapsed_s, 1),
                        },
                    )

                def _call_reconcile() -> Any:
                    reconcile_fn = rt.control.reconcile
                    try:
                        sig = inspect.signature(reconcile_fn)
                        accepts_model_cb = (
                            "on_model_start" in sig.parameters
                            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                        )
                    except (TypeError, ValueError):
                        accepts_model_cb = False
                    if accepts_model_cb:
                        return reconcile_fn(
                            want,
                            on_progress=_reconcile_progress,
                            on_model_start=_on_model_start,
                        )
                    return reconcile_fn(want, on_progress=_reconcile_progress)

                result = await asyncio.to_thread(_call_reconcile)
                rt.mutation_epoch += 1
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(rt.routes.refresh)
                _publish_reconciliation(rt.hub, result)
            finally:
                rt.busy = None
                rt.mutation_epoch += 1
                rt.completed_mutation_epoch = rt.mutation_epoch
        return result
    finally:
        rt.reconcile_pending = False


def _progress_publisher(
    hub: Hub, key: str, boot: _legacy.BootTracker | None = None
) -> Callable[[Any], None]:
    """A ``control.ProgressCallback`` that turns each event into an SSE frame.

    Called from the worker thread ``control.start`` runs in, which is why
    ``Hub.publish`` hops to the loop rather than touching a queue directly.
    """

    def on_progress(event: Any) -> None:
        if boot is not None:
            boot.record(key, event.kind, event.marker_index, event.elapsed_s, getattr(event, "text", ""))
        hub.publish(
            "progress",
            {
                "key": key,
                "kind": event.kind,
                "text": event.text,
                "marker_index": event.marker_index,
                "elapsed_s": round(event.elapsed_s, 1),
            },
        )

    return on_progress


def _publish_reconciliation(hub: Hub, result: Any) -> None:
    if result is None:
        return
    hub.publish(
        "notice",
        {
            "level": "info",
            "reason": "reconciled",
            "message": (
                f"reconcile: {len(result.already_live)} already live, "
                f"{len(result.booting)} booting, {len(result.started)} started, "
                f"{len(result.refused)} refused"
            ),
            "already_live": list(result.already_live),
            "booting": list(result.booting),
            "started": [r.key for r in result.started],
            "refused": [{"key": r.key, "reason": r.reason, "message": r.message} for r in result.refused],
        },
    )


# ==========================================================================
# Refusals
# ==========================================================================


def _refusal(status: int, reason: str, message: str, **extra: Any) -> JSONResponse:
    """The one refusal shape. ``reason`` is the machine-readable half and is
    the same vocabulary ``control.Refusal`` uses, so a refusal decided here
    from the snapshot and one decided there against reality are
    indistinguishable to a client."""
    return JSONResponse({"error": {"reason": reason, "message": message, **extra}}, status_code=status)


def _accepted(action: str, key: str, **extra: Any) -> JSONResponse:
    """202. Names the action and the model, so a caller that fires and forgets
    still has something to correlate the SSE frames against."""
    return JSONResponse({"accepted": True, "action": action, "model": key, **extra}, status_code=202)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _trigger_abort(rt: Runtime, key: str | None) -> bool:
    """Signal an abort in-memory immediately and stop the unit off the event loop.

    Returns whether a boot was in flight to cancel. Handles both boots already
    inside ``Control.start`` (with generation pinning so a delayed stop never
    kills a subsequent boot) and boots accepted via 202 whose worker thread has
    not entered ``Control.start`` yet.
    """
    gen_fn = getattr(rt.control, "boot_generation", None)
    gen = gen_fn(key) if (key is not None and callable(gen_fn)) else None
    abort_fn = rt.control.abort
    if abort_fn(key, stop_unit=False):
        if gen is not None and _accepts_kwarg(abort_fn, "generation"):
            asyncio.create_task(
                asyncio.to_thread(abort_fn, key, stop_unit=True, generation=gen)
            )
        else:
            asyncio.create_task(asyncio.to_thread(abort_fn, key, stop_unit=True))
        return True
    if (
        rt.busy is not None
        and rt.busy.get("action") in ("start", "switch", "reconcile")
        and (key is None or rt.busy.get("key") == key)
    ):
        rt.aborted_mutations.add(rt.active_mutation_id)
        return True
    return False


def _precheck(rt: Runtime, key: str, action: str) -> JSONResponse | None:
    """Answer from the snapshot whatever can be answered without a subprocess.

    Everything here is also re-checked inside ``Control`` against reality; this
    exists so the common refusals come back on the POST rather than as a notice
    the caller has to be watching a stream to see.
    """
    model = rt.registry.models.get(key)
    if model is None:
        return _refusal(
            404,
            "unknown_model",
            f"no model {key!r} in the registry",
            known=list(rt.registry.models),
        )
    if action == "abort":
        return None
    live = rt.routes.live()
    if rt.busy is not None:
        return _refusal(
            409,
            "busy",
            f"servedeck is already running {rt.busy['label']}",
            busy=rt.busy,
        )
    if action in ("start", "switch") and key in live:
        return _refusal(
            409,
            "already_live",
            f"{live[key].unit} already exists ({live[key].unit_state}); stop it first",
            live_key=key,
        )
    if action == "start" and model.slot == "main":
        holder = _main_holder(rt, live)
        if holder is not None:
            return _refusal(
                409,
                "main_slot_busy",
                f"the main slot is held by {holder} — use POST /api/switch/{key}",
                live_key=holder,
            )
    if action == "switch" and model.slot != "main":
        return _refusal(
            409,
            "not_main_slot",
            f"{key} is a {model.slot} model; switch only replaces the main slot",
        )
    if action == "stop" and key not in live:
        return _refusal(409, "not_live", f"no unit exists for {key}", live_key=None)
    if action in ("start", "switch"):
        spec = rt.specs.get(key)
        if spec is not None and not spec.ctx_tokens:
            # `ctx = "native"` that could not be read. Caught here so the
            # operator gets a sentence naming the checkpoint, instead of a
            # RegistryError raised inside a background thread and surfacing as
            # a notice they have to be watching a stream to see.
            return _refusal(
                409,
                "ctx_unresolved",
                spec.ctx_error or f"{key} has no known context length",
            )
    return None


def _main_holder(rt: Runtime, live: dict[str, _routes.LiveView]) -> str | None:
    for key, model in rt.registry.models.items():
        if model.slot == "main" and key in live:
            return key
    return None


#: Methods that change something. GET/HEAD/OPTIONS are readable by anyone who
#: can reach the port, which on loopback is the operator.
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_EXTRA_STATE_PATHS = frozenset({"/tokenize", "/detokenize", "/metrics"})
_LIVENESS_PASSTHROUGH_PATHS = frozenset({"/health", "/ping"})
_SAFE_HEALTH_METHODS = frozenset({"GET", "HEAD"})
_PROXY_FORWARD_HEADERS = ("forwarded", "x-forwarded-for", "x-real-ip")
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::"})
_DEFAULT_PROXY_PORTS = frozenset({80, 443})
_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    # `same-origin` (not `no-referrer`): omits Referer on every cross-origin
    # request while letting Chromium send the real same-origin `Origin` header
    # on `<form method="post" action="/api/auth/login">` instead of `Origin: null`.
    ("Referrer-Policy", "same-origin"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
)
_DASHBOARD_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'self'"
)


def _cli_host_args(argv: Sequence[str]) -> list[str]:
    hosts: list[str] = []
    it = iter(argv)
    for arg in it:
        if arg == "--":
            break
        if arg == "--host":
            val = next(it, None)
            if val is not None:
                hosts.append(val)
        elif arg.startswith("--host="):
            hosts.append(arg[len("--host=") :])
    return hosts


def _cli_has_flag(argv: Sequence[str], names: frozenset[str]) -> bool:
    for arg in argv:
        if arg == "--":
            break
        if arg in names or any(arg.startswith(f"{name}=") for name in names):
            return True
    return False


def _assert_bind_allowed(settings: _settings.Settings) -> None:
    """Layer-2 guard: refuse ASGI lifespan startup on any non-loopback, Unix
    socket, or pre-bound fd bind unless ``SERVEDECK_API_TOKEN_FILE`` is loaded."""
    if settings.api_token is not None:
        return
    if (
        os.environ.get("UVICORN_UDS", "").strip()
        or os.environ.get("UVICORN_FD", "").strip()
        or _cli_has_flag(sys.argv[1:], frozenset({"--uds", "--fd"}))
    ):
        raise RuntimeError(
            "servedeck: --uds/--fd bind requires SERVEDECK_API_TOKEN_FILE (mode 0600)"
        )
    candidates: list[str] = [settings.listen_host]
    uvicorn_host = os.environ.get("UVICORN_HOST", "").strip()
    if uvicorn_host:
        candidates.append(uvicorn_host)
    candidates.extend(_cli_host_args(sys.argv[1:]))
    for host in candidates:
        if not _settings.is_loopback_host(host):
            raise RuntimeError(
                "servedeck: non-loopback bind requires SERVEDECK_API_TOKEN_FILE (mode 0600)"
            )


def _strip_ipv6_brackets(host: str) -> str:
    h = host.strip()
    if h.startswith("[") and h.endswith("]"):
        return h[1:-1]
    return h


def _local_interface_ips() -> frozenset[str]:
    """Best-effort non-blocking discovery of local non-wildcard interface IPs
    for wildcard binds (0.0.0.0 / ::) when Bearer auth is active. Uses UDP
    getsockname (zero packets, zero DNS lookups)."""
    ips: set[str] = set()
    for family, target in ((socket.AF_INET, ("192.0.2.1", 80)), (socket.AF_INET6, ("2001:db8::1", 80))):
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as s:
                s.connect(target)
                addr = s.getsockname()[0]
            parsed = ipaddress.ip_address(addr.split("%", 1)[0])
            if not parsed.is_unspecified:
                ips.add(str(parsed).lower())
        except OSError:
            continue
    return frozenset(ips)


def _parse_extra_hosts(raw_env: str) -> dict[str, set[int] | None]:
    """Parse ``SERVEDECK_EXTRA_HOSTS`` entries as ``host`` (allows own_ports +
    80/443 + portless) or ``host:port`` / ``[ipv6]:port`` (pins that port)."""
    parsed: dict[str, set[int] | None] = {}
    for item in raw_env.split(","):
        raw = item.strip().lower()
        if (
            not raw
            or any(c in raw for c in ("@", "/", "\\", "?", "#", "%"))
            or any(ch.isspace() for ch in raw)
        ):
            continue
        # Bare IPv6 address without brackets (e.g. "fd00::1") — wrap before urlsplit.
        candidate = f"[{raw}]" if raw.count(":") >= 2 and not raw.startswith("[") else raw
        try:
            parts = urlsplit(f"http://{candidate}")
            hostname = parts.hostname
            port = parts.port
        except ValueError:
            continue
        if not hostname or hostname in _WILDCARD_HOSTS:
            continue
        canonical = f"[{hostname}]" if ":" in hostname else hostname
        expected = f"{canonical}:{port}" if port is not None else canonical
        if candidate != expected:
            continue
        if port is not None:
            if not 1 <= port <= 65535:
                continue
            existing = parsed.get(hostname)
            if existing is None and hostname in parsed:
                continue  # bare host entry already allows own + 80/443
            parsed.setdefault(hostname, set()).add(port)
        else:
            parsed[hostname] = None
    return parsed


def _allowed_host_rules(
    settings: _settings.Settings, *, allow_test_host: bool, request: Request | None = None
) -> dict[str, set[int] | None]:
    """Map allowed hostname -> explicit extra ports (empty set = own_ports only,
    None = own_ports | {80, 443} and portless Host)."""
    rules: dict[str, set[int] | None] = {h: set() for h in _settings.LOOPBACK_HOSTS}
    if settings.api_token is not None:
        listen_l = _strip_ipv6_brackets(settings.listen_host).lower()
        if listen_l in _WILDCARD_HOSTS:
            for ip in _local_interface_ips():
                rules.setdefault(ip, set())
        elif listen_l and not _settings.is_loopback_host(listen_l):
            rules.setdefault(listen_l, set())
        if request is not None:
            server = request.scope.get("server")
            if isinstance(server, (tuple, list)) and len(server) >= 1 and isinstance(server[0], str):
                bind_l = _strip_ipv6_brackets(server[0]).lower()
                if bind_l in _WILDCARD_HOSTS:
                    for ip in _local_interface_ips():
                        rules.setdefault(ip, set())
                elif (
                    bind_l
                    and bind_l != "testserver"
                    and not bind_l.startswith("/")
                    and not _settings.is_loopback_host(bind_l)
                ):
                    rules.setdefault(bind_l, set())
        for host, ports in _parse_extra_hosts(os.environ.get("SERVEDECK_EXTRA_HOSTS", "")).items():
            if ports is None:
                rules[host] = None
            elif host not in rules or rules[host] is not None:
                rules.setdefault(host, set()).update(ports)
    if allow_test_host:
        rules.setdefault("testserver", set())
    return rules


def _allowed_hostnames(settings: _settings.Settings, *, allow_test_host: bool) -> frozenset[str]:
    return frozenset(_allowed_host_rules(settings, allow_test_host=allow_test_host))


def _is_uds_scope(request: Request) -> bool:
    server = request.scope.get("server")
    return isinstance(server, (tuple, list)) and len(server) >= 2 and server[1] is None


def _own_ports(request: Request, settings: _settings.Settings, *, allow_test_host: bool) -> set[int]:
    server = request.scope.get("server")
    if isinstance(server, (tuple, list)) and len(server) >= 2:
        bind_host, bind_port = server[0], server[1]
        if (
            isinstance(bind_port, int)
            and not isinstance(bind_port, bool)
            and 1 <= bind_port <= 65535
            and not (allow_test_host and bind_host == "testserver")
        ):
            return {bind_port}
    return {settings.listen_port}


def _parse_host_header(request: Request) -> tuple[str, int | None] | None:
    host_values = request.headers.getlist("host")
    if len(host_values) != 1:
        return None
    raw_host = host_values[0].strip().lower()
    if (
        not raw_host
        or any(c in raw_host for c in ("@", "/", "\\", "?", "#", "%"))
        or any(ch.isspace() for ch in raw_host)
    ):
        return None
    try:
        parts = urlsplit(f"http://{raw_host}")
        hostname = parts.hostname
        port = parts.port
    except ValueError:
        return None
    if hostname is None:
        return None
    canonical = f"[{hostname}]" if ":" in hostname else hostname
    expected = f"{canonical}:{port}" if port is not None else canonical
    if raw_host != expected:
        return None
    return hostname, port


def _host_header_allowed(
    request: Request, settings: _settings.Settings, *, allow_test_host: bool
) -> bool:
    parsed = _parse_host_header(request)
    if parsed is None:
        return False
    hostname, port = parsed
    rules = _allowed_host_rules(settings, allow_test_host=allow_test_host, request=request)
    if hostname not in rules:
        return False
    extra_ports = rules[hostname]
    own_ports = _own_ports(request, settings, allow_test_host=allow_test_host)
    if port is not None:
        if not 1 <= port <= 65535:
            return False
        if port in own_ports:
            return True
        if extra_ports is None:
            return port in _DEFAULT_PROXY_PORTS
        return port in extra_ports
    # Portless Host header
    if allow_test_host and hostname == "testserver":
        return True
    if 80 in own_ports:
        return True
    if settings.api_token is not None and _is_uds_scope(request) and hostname in _settings.LOOPBACK_HOSTS:
        return True
    if extra_ports is None:
        return True
    return bool(extra_ports & _DEFAULT_PROXY_PORTS)


def _is_https_request(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    xfp = request.headers.get("x-forwarded-proto", "")
    first = xfp.split(",", 1)[0].strip().lower()
    return first == "https"


def _session_cookie_from(request: Request) -> str | None:
    https = _is_https_request(request)
    val = request.cookies.get(_SESSION_COOKIE_HTTPS)
    if val:
        return val
    if not https:
        return request.cookies.get(_SESSION_COOKIE_HTTP)
    return None


def _wants_html(request: Request) -> bool:
    accept = request.headers.get("accept", "")
    if not accept:
        return False
    for part in accept.split(","):
        media = part.split(";", 1)[0].strip().lower()
        if media == "text/html":
            return True
    return False


def _has_proxy_headers(request: Request) -> bool:
    return any(request.headers.getlist(h) for h in _PROXY_FORWARD_HEADERS)


def _apply_security_headers(response: Response, *, csp: str | None = None) -> Response:
    for header, value in _SECURITY_HEADERS:
        response.headers.setdefault(header, value)
    if csp is not None:
        response.headers.setdefault("Content-Security-Policy", csp)
    return response


def _render_login_html(
    request: Request,
    *,
    status_code: int = 200,
    error_message: str | None = None,
    include_www_auth: bool = False,
) -> HTMLResponse:
    nonce = secrets.token_urlsafe(16)
    csrf_token = secrets.token_urlsafe(32)
    https = _is_https_request(request)
    err_html = (
        f'<p class="err" role="alert">{html.escape(error_message)}</p>'
        if error_message
        else ""
    )
    body = (
        "<!doctype html>"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>servedeck — Sign in</title>"
        f'<style nonce="{nonce}">'
        "body{font-family:system-ui,-apple-system,sans-serif;background:#111318;color:#e7e9ee;"
        "margin:0;min-height:100vh;display:grid;place-items:center;padding:24px}"
        ".card{width:100%;max-width:380px;background:#1a1d24;border:1px solid #2b303c;"
        "border-radius:10px;padding:24px;box-sizing:border-box}"
        "h1{margin:0 0 8px;font-size:18px}p{margin:0 0 16px;font-size:13px;color:#a9b0be}"
        "label{display:block;font-size:12px;margin-bottom:6px;color:#cfd5e1}"
        "input[type=password]{width:100%;box-sizing:border-box;padding:10px 12px;border-radius:6px;"
        "border:1px solid #384052;background:#111318;color:#fff;font-size:14px;margin-bottom:14px}"
        "button{width:100%;padding:10px 14px;border:0;border-radius:6px;background:#3b82f6;"
        "color:#fff;font-weight:600;font-size:14px;cursor:pointer}"
        ".err{color:#fecaca;background:#451a1a;border:1px solid #7f1d1d;border-radius:6px;"
        "padding:8px 10px;margin-bottom:14px;font-size:13px}"
        "</style></head><body>"
        '<main class="card"><h1>servedeck</h1>'
        "<p>Enter the server API token from SERVEDECK_API_TOKEN_FILE to access the dashboard.</p>"
        f"{err_html}"
        '<form method="post" action="/api/auth/login" autocomplete="off">'
        f'<input type="hidden" name="csrf_token" value="{html.escape(csrf_token)}">'
        '<label for="tok">API Token</label>'
        '<input id="tok" name="token" type="password" autocomplete="current-password" required autofocus>'
        '<button type="submit">Sign in</button>'
        "</form></main></body></html>"
    )
    headers = {
        "Cache-Control": "no-store",
        "Content-Security-Policy": (
            f"default-src 'none'; style-src 'nonce-{nonce}'; "
            "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
        ),
    }
    if include_www_auth:
        headers["WWW-Authenticate"] = 'Bearer realm="servedeck"'
    resp = HTMLResponse(body, status_code=status_code, headers=headers)
    # TODO(security): plain-HTTP local/LAN dashboard mode cannot set Secure on
    # the login CSRF cookie without breaking http://127.0.0.1 / LAN browsers;
    # set Secure automatically whenever the request arrives over HTTPS.
    resp.set_cookie(
        key=_LOGIN_CSRF_COOKIE,
        value=csrf_token,
        httponly=True,
        samesite="strict",
        secure=https,
        path="/",
        max_age=900,
    )
    return _apply_security_headers(resp)


def _set_session_cookie(response: Response, request: Request, raw_sid: str) -> None:
    https = _is_https_request(request)
    # TODO(security): plain-HTTP loopback/LAN mode omits Secure so browsers
    # send the HttpOnly session cookie over http://127.0.0.1; HTTPS deployments
    # automatically use the __Host- cookie prefix with Secure=True.
    cookie_name = _SESSION_COOKIE_HTTPS if https else _SESSION_COOKIE_HTTP
    response.set_cookie(
        key=cookie_name,
        value=raw_sid,
        httponly=True,
        samesite="strict",
        secure=https,
        path="/",
        max_age=int(_SESSION_ABS_TTL_S),
    )


def _clear_session_cookies(response: Response, request: Request) -> None:
    https = _is_https_request(request)
    response.delete_cookie(_SESSION_COOKIE_HTTP, path="/")
    # RFC 6265bis: __Host- cookies must always carry Secure=True.
    response.delete_cookie(_SESSION_COOKIE_HTTPS, path="/", secure=True)
    response.delete_cookie(_LOGIN_CSRF_COOKIE, path="/", secure=https)


def _parse_bearer_token(header_value: str) -> bytes | None:
    if not header_value.startswith("Bearer "):
        return None
    raw_tok = header_value[7:]
    if not raw_tok or any(ch.isspace() for ch in raw_tok):
        return None
    try:
        return raw_tok.encode("ascii")
    except UnicodeEncodeError:
        return None


def _unauthorized_response() -> JSONResponse:
    return _apply_security_headers(
        JSONResponse(
            {"error": "unauthorized"},
            status_code=401,
            headers={
                "WWW-Authenticate": 'Bearer realm="servedeck"',
                "Cache-Control": "no-store",
            },
        )
    )


def _make_security_guard(rt: Runtime, *, allow_test_host: bool) -> Callable[[Request, Callable[[Request], Any]], Any]:
    """Outermost LIFO middleware enforcing Layer-3 bind/peer isolation, strict
    ``Host`` allowlisting (always on), constant-time Bearer or HttpOnly browser
    session auth whenever ``SERVEDECK_API_TOKEN_FILE`` is configured, dot-segment
    rejection, and HTTP security headers."""

    async def _security_guard(request: Request, call_next: Callable[[Request], Any]) -> Any:
        token = rt.settings.api_token
        server = request.scope.get("server")
        bind_host = (
            server[0]
            if isinstance(server, (tuple, list)) and len(server) >= 1 and server[0] is not None
            else None
        )
        client_host = request.client.host if request.client is not None else None
        peer_norm = client_host.lower() if isinstance(client_host, str) else None

        if token is None:
            if not allow_test_host and (bind_host is None or client_host is None):
                log.critical(
                    "servedeck.security.missing_endpoint_without_token bind=%r peer=%r path=%s",
                    bind_host,
                    client_host,
                    request.url.path,
                )
                return _apply_security_headers(
                    JSONResponse({"error": "non_loopback_requires_token"}, status_code=403)
                )
            allowed_binds = (
                _settings.LOOPBACK_HOSTS
                | _settings.LOOPBACK_PEER_IPS
                | ({"testserver"} if allow_test_host else set())
            )
            allowed_peers = _settings.LOOPBACK_PEER_IPS | (
                {"testclient"} if allow_test_host else set()
            )
            bind_norm = _strip_ipv6_brackets(bind_host).lower() if isinstance(bind_host, str) else None
            if (bind_host is not None and (bind_norm is None or bind_norm not in allowed_binds)) or (
                client_host is not None and (peer_norm is None or peer_norm not in allowed_peers)
            ):
                log.critical(
                    "servedeck.security.non_loopback_without_token bind=%r peer=%r path=%s",
                    bind_host,
                    client_host,
                    request.url.path,
                )
                return _apply_security_headers(
                    JSONResponse({"error": "non_loopback_requires_token"}, status_code=403)
                )

        if not _host_header_allowed(request, rt.settings, allow_test_host=allow_test_host):
            return _apply_security_headers(JSONResponse({"error": "invalid_host"}, status_code=403))

        request.state.authenticated = False
        request.state.auth_method = "none"
        request.state.csrf_token = None
        path = request.url.path
        method = request.method.upper()
        raw_path = request.scope.get("raw_path")

        if token is not None:
            auth_headers = request.headers.getlist("authorization")
            has_auth = len(auth_headers) > 0
            bearer_authed = False
            if len(auth_headers) == 1:
                got = _parse_bearer_token(auth_headers[0])
                bearer_authed = got is not None and hmac.compare_digest(got, token)
            session = None if has_auth else rt.sessions.get(_session_cookie_from(request))

            if bearer_authed:
                request.state.authenticated = True
                request.state.auth_method = "bearer"
            elif session is not None:
                request.state.authenticated = True
                request.state.auth_method = "session"
                request.state.csrf_token = session.csrf_token

            loopback_peers = _settings.LOOPBACK_PEER_IPS | (
                {"testclient"} if allow_test_host else set()
            )
            peer_is_loopback = peer_norm is not None and peer_norm in loopback_peers
            parsed_host = _parse_host_header(request)
            host_is_loopback = parsed_host is not None and (
                parsed_host[0] in _settings.LOOPBACK_HOSTS
                or (allow_test_host and parsed_host[0] == "testserver")
            )
            direct_loopback_health = (
                method in _SAFE_HEALTH_METHODS
                and (path == "/api/health" or path in _LIVENESS_PASSTHROUGH_PATHS)
                and raw_path in (None, b"", path.encode("ascii"))
                and peer_is_loopback
                and host_is_loopback
                and not _has_proxy_headers(request)
            )
            auth_surface = (
                (method == "GET" and path in ("/auth/login", "/api/auth/session"))
                or (method == "POST" and path == "/api/auth/login")
            )

            if direct_loopback_health:
                if has_auth and not bearer_authed:
                    return _unauthorized_response()
            elif auth_surface:
                if has_auth and not bearer_authed:
                    return _unauthorized_response()
            elif not request.state.authenticated:
                if method == "GET" and path == "/" and _wants_html(request):
                    return _render_login_html(request, status_code=401, include_www_auth=True)
                return _unauthorized_response()

            # Cookie-authenticated unsafe requests MUST carry a valid CSRF token
            # in addition to passing _same_origin_only. Exempt /api/auth/login
            # itself: form logins validate _LOGIN_CSRF_COOKIE in auth_login(),
            # and JSON logins validate the shared API token in the body.
            if (
                request.state.auth_method == "session"
                and method in _UNSAFE_METHODS
                and path != "/api/auth/login"
            ):
                got_csrf = request.headers.get("x-servedeck-csrf", "")
                expected_csrf = request.state.csrf_token or ""
                if not got_csrf or not hmac.compare_digest(got_csrf, expected_csrf):
                    return _apply_security_headers(
                        JSONResponse({"error": "invalid_csrf"}, status_code=403)
                    )

        if _gateway._has_invalid_path(request):
            return _apply_security_headers(
                JSONResponse({"error": "invalid_path"}, status_code=400)
            )

        response = await call_next(request)
        csp = _DASHBOARD_CSP if (method == "GET" and path in ("/", "/index.html")) else None
        return _apply_security_headers(response, csp=csp)

    return _security_guard


async def _same_origin_only(request: Request, call_next: Callable[[Request], Any]) -> Any:
    """Refuse a cross-origin write to the control API and stateful gateway
    passthrough endpoints (``/tokenize``, ``/detokenize``, ``/metrics``).

    Every mutation route takes its key in the PATH and no body, so
    ``POST /api/models/flashnext/stop`` is a CORS "simple request": any page
    in the operator's browser — any tab, any ad frame — can send it with
    ``fetch(..., {mode: "no-cors"})``, get an opaque response back, and stop
    the model, switch the card or rewrite every client's config, with nothing
    in the journal but an access line. When running without a Bearer token on
    single-UID loopback, ``Origin`` / ``Sec-Fetch-Site`` distinguish the
    dashboard from another web page.

    Non-browser callers (the CLI, curl, a script) send neither header and are
    unaffected; the gateway under ``/v1`` is deliberately NOT covered, because
    a local tool calling the OpenAI API from a browser page is a use case, not
    an attack, and it cannot change anything.
    """
    path = _gateway._normalize_path(request.url.path)
    if request.method in _UNSAFE_METHODS and (
        path.startswith("/api/") or path in _EXTRA_STATE_PATHS
    ):
        origins = request.headers.getlist("origin")
        if len(origins) > 1 or (len(origins) == 1 and not _origin_is_ours(request, origins[0])):
            bad_origin = ", ".join(origins)
            return JSONResponse(
                {
                    "error": "cross_origin",
                    "message": (
                        f"refusing a {request.method} from {bad_origin}: the servedeck control API "
                        "is only writable from its own page or from a terminal"
                    ),
                },
                status_code=403,
            )
        sfs_raw = request.headers.getlist("sec-fetch-site")
        if len(sfs_raw) > 1:
            return JSONResponse(
                {
                    "error": "cross_origin",
                    "message": (
                        f"refusing a {request.method} with multiple Sec-Fetch-Site headers: "
                        "the servedeck control API is only writable from its own page or from a terminal"
                    ),
                },
                status_code=403,
            )
        sec_fetch_site = (sfs_raw[0] if sfs_raw else "").strip().lower()
        if sec_fetch_site and sec_fetch_site != "same-origin":
            return JSONResponse(
                {
                    "error": "cross_origin",
                    "message": (
                        f"refusing a {request.method} with Sec-Fetch-Site={sec_fetch_site!r}: "
                        "the servedeck control API is only writable from its own page or from a terminal"
                    ),
                },
                status_code=403,
            )
    return await call_next(request)


def _origin_is_ours(request: Request, origin: str) -> bool:
    """True when ``origin`` names this server's own host:port (or a configured
    ``SERVEDECK_EXTRA_HOSTS`` reverse-proxy origin when Bearer auth is active)."""
    raw = origin.strip()
    if not raw or "%" in raw or any(ch.isspace() for ch in raw):
        return False
    try:
        parts = urlsplit(raw)
        parsed_port = parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or parts.hostname is None:
        return False
    if parts.path != "" or parts.query or parts.fragment or parts.username or parts.password:
        return False
    port = parsed_port if parsed_port is not None else (443 if parts.scheme == "https" else 80)
    hostname = parts.hostname.lower()
    own_ports = {request.url.port or 0}
    rt = getattr(request.app.state, "rt", None)
    if rt is None:
        return hostname in _settings.LOOPBACK_HOSTS and port in own_ports
    own_ports.update(_own_ports(request, rt.settings, allow_test_host=True))
    rules = _allowed_host_rules(rt.settings, allow_test_host=False, request=request)
    if hostname not in rules:
        return False
    extra_ports = rules[hostname]
    if port in own_ports:
        return True
    if extra_ports is None:
        return port in _DEFAULT_PROXY_PORTS
    return port in extra_ports


def _claim(rt: Runtime, action: str, key: str, label: str) -> int:
    """Mark servedeck busy in the handler, before the work is scheduled.

    ``_run_mutation`` used to set ``busy`` itself, which happens only once the
    event loop gets round to the task — so two Applies arriving in the same
    tick both passed ``_precheck`` and both ran, restarting the model twice.
    A handler calls this immediately after a clean precheck, with no ``await``
    in between, which is what makes the check-then-claim atomic.
    """
    rt.mutation_epoch += 1
    rt.active_mutation_id += 1
    rt.busy = {"action": action, "key": key, "label": label}
    return rt.active_mutation_id


async def _run_mutation(
    rt: Runtime,
    label: str,
    work: Callable[[], Any],
    *,
    action: str = "",
    key: str = "",
    mutation_id: int | None = None,
) -> None:
    """Run one blocking Control call in a thread, reporting whatever it says."""
    mut_id = mutation_id if mutation_id is not None else rt.active_mutation_id
    async with rt.lock:
        rt.mutation_epoch += 1
        rt.busy = {"action": action or label, "key": key, "label": label}
        try:
            if mut_id in rt.aborted_mutations:
                rt.aborted_mutations.discard(mut_id)
                unit_name = f"{rt.settings.unit_prefix}{key}" if key else ""
                _publish_result(
                    rt.hub,
                    label,
                    _control.StartResult(
                        key=key,
                        unit=unit_name,
                        ready=False,
                        elapsed_s=0.0,
                        aborted=True,
                        failure="aborted before launch",
                    ),
                    boot=rt.boot,
                )
            else:
                rt.hub.publish(
                    "notice",
                    {"level": "info", "reason": "started", "message": f"{label}: running", "key": key or None},
                )
                try:
                    result = await asyncio.to_thread(work)
                except Exception as exc:  # noqa: BLE001 - a failed mutation is a notice
                    log.exception("%s failed", label)
                    rt.mutation_epoch += 1
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(rt.routes.refresh)
                    rt.boot.finish(failed=True)
                    rt.hub.publish(
                        "notice",
                        {
                            "level": "error",
                            "reason": "exception",
                            "message": f"{label}: {type(exc).__name__}: {exc}",
                            "key": key or None,
                        },
                    )
                else:
                    # Refresh liveness BEFORE announcing: a client acts on the
                    # notice at once, and the precheck and the gateway both
                    # judge it by this snapshot. Announced first, a start sent
                    # on "stopped" was refused 409 already_live by the unit just
                    # stopped, and a request sent on "ready" got 503 "still
                    # starting" (2026-10-18).
                    rt.mutation_epoch += 1
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(rt.routes.refresh)
                    _publish_result(rt.hub, label, result, boot=rt.boot)
        finally:
            # Every exit path (early abort, exception, or normal result) has
            # announced its outcome before `busy` clears, and marks
            # `completed_mutation_epoch` so GET /api/state refreshes on demand
            # if called before the post-lock rebuild completes.
            rt.aborted_mutations.discard(mut_id)
            rt.busy = None
            rt.mutation_epoch += 1
            rt.completed_mutation_epoch = rt.mutation_epoch
    epoch_after = rt.mutation_epoch
    with contextlib.suppress(Exception):
        state = await build_state(rt)
        if epoch_after == rt.mutation_epoch:
            _install_state(rt, state, epoch_after, always_publish=True)


def _finish_boot_for_result(result: Any, boot: _legacy.BootTracker | None) -> None:
    if boot is None:
        return
    if isinstance(result, _control.Refusal):
        boot.finish(clear=True)
    elif isinstance(result, _control.StartResult):
        aborted = not result.ready and result.aborted
        if aborted:
            boot.finish(clear=True)
        elif not result.ready:
            boot.finish(failed=True)
    elif isinstance(result, _control.StopResult):
        boot.finish(clear=True)
    elif isinstance(result, _control.SwitchResult):
        _finish_boot_for_result(result.started, boot)


def _publish_result(
    hub: Hub, label: str, result: Any, *, boot: _legacy.BootTracker | None = None
) -> None:
    _finish_boot_for_result(result, boot)
    if isinstance(result, _control.Refusal):
        hub.publish(
            "notice",
            {
                "level": "error",
                "reason": result.reason,
                "message": f"{label}: {result.message}",
                "key": result.key,
                "live_key": result.live_key,
            },
        )
        return
    if isinstance(result, _control.StartResult):
        aborted = not result.ready and result.aborted
        hub.publish(
            "notice",
            {
                "level": "info" if result.ready else ("warn" if aborted else "error"),
                "reason": "ready" if result.ready else ("aborted" if aborted else "boot_failed"),
                "message": (
                    f"{label}: {result.key} ready in {result.elapsed_s:.0f}s"
                    if result.ready
                    else f"{label}: {result.failure}"
                ),
                "key": result.key,
                "markers": list(result.markers),
                "journal": list(result.journal),
            },
        )
        return
    if isinstance(result, _control.StopResult):
        hub.publish(
            "notice",
            {
                "level": "info",
                "reason": "stopped",
                "message": (
                    f"{label}: {result.unit} stopped"
                    + (f" (released ~{result.held_mib} MiB)" if result.held_mib else "")
                ),
                "key": result.key,
            },
        )
        return
    if isinstance(result, _control.SwitchResult):
        _publish_result(hub, label, result.started, boot=None)
        return
    if isinstance(result, _control.Adoption):
        hub.publish(
            "notice",
            {
                "level": "info",
                "reason": "adopted",
                "message": (
                    f"{label}: adopted {result.adopted or 'nothing'}"
                    + (f"; unknown units {result.unknown_units}" if result.unknown_units else "")
                ),
                "adopted": list(result.adopted),
                "unknown_units": list(result.unknown_units),
            },
        )
        return
    if isinstance(result, _control.Reconciliation):
        _publish_reconciliation(hub, result)


# ==========================================================================
# App
# ==========================================================================


def build_control(
    settings: _settings.Settings,
    registry: _models.Registry,
    adapter: _RegistryAdapter | None = None,
) -> _control.Control:
    """A ``Control`` wired to this registry and this box's settings.

    Public because ``servedeck.cli`` needs exactly this when the dashboard is
    not running: the CLI's fallback drives the same supervisor in-process
    rather than a second, subtly different one.
    """
    return _control.Control(
        adapter or _RegistryAdapter(registry),
        margin_mib=registry.gpu.margin_mib,
        total_mib=registry.gpu.total_mib,
        unit_prefix=settings.unit_prefix,
        desired_path=settings.desired_path,
    )


def build_runtime(
    settings: _settings.Settings | None = None,
    *,
    registry: _models.Registry | None = None,
    control: Any | None = None,
    client: httpx.AsyncClient | None = None,
) -> Runtime:
    """Assemble a Runtime. Every dependency is injectable, which is how the API
    tests drive every route with a fake Control and no systemd."""
    settings = settings or _settings.get()
    registry = registry if registry is not None else _models.load(settings.models_path)
    adapter = _RegistryAdapter(registry)
    if control is None:
        control = build_control(settings, registry, adapter)
    # ONE context resolution for the whole process. The adapter already read
    # every `ctx = "native"` off disk at load; handing the same answers to the
    # route table means the gateway's `max_model_len`, the page's ctx column
    # and the `--max-model-len` a model is actually launched with cannot
    # disagree — which they could when each resolved its own.
    routes = _routes.RegistryRoutes(
        registry, control, ctx_resolver=lambda m: adapter.specs[m.key].ctx_tokens
    )
    return Runtime(
        settings=settings,
        registry=registry,
        specs=adapter.specs,
        control=control,
        routes=routes,
        hub=Hub(),
        client=client or httpx.AsyncClient(timeout=10.0, trust_env=False),
    )


def _build_venv_bin(build: _models.Build | None) -> str:
    """``<venv>/bin`` for one ``[builds.<name>]`` table.

    ``~`` is expanded here rather than passed through: this string becomes
    argv[0]'s directory, and ``execve`` does not expand ``~`` — a literal one
    produces "No such file or directory" naming a path that plainly exists,
    which is among the least legible failures available. ``render_env`` expands
    the same two paths for ``PATH``/``CUDA_HOME``, for the same reason.
    """
    if build is None:
        return ""
    root = Path(build.venv).expanduser()
    return str(root if root.name == "bin" else root / "bin")


@dataclass(frozen=True)
class ModelSpecAdapter:
    """One ``models.Model`` as a ``control.ModelSpec``.

    Built ONCE, at load, for every model — not per call. ``ctx_tokens`` is the
    reason: resolving ``ctx = "native"`` reads the checkpoint's config.json off
    disk, and a property would do that on every ``control.live()`` probe.
    Resolving it here also means the value is settled before anything can try
    to launch with it.

    ``ctx_tokens`` is 0, and only 0, when ``native`` could not be read.
    :meth:`render_argv` then refuses rather than launching a model with a
    context length nobody measured — and ``app._precheck`` catches that case
    before a POST is ever accepted, so the refusal reaches the operator as a
    409 instead of as a traceback in a background task.
    """

    model: _models.Model
    #: The resolved ``[builds.<name>]`` table this model launches from. Carried
    #: rather than looked up per call because ``render_env`` needs it on every
    #: launch and a registry lookup inside the Protocol's methods would put the
    #: registry back into the supervisor's dependency set.
    build: _models.Build | None
    key: str
    id: str
    slot: str
    port: int
    vram_mib: int | None
    ctx_tokens: int
    venv_bin: str
    ctx_error: str | None = None
    #: The registry's proven utilisation (``models.toml`` ``util``), which
    #: ``control.compute_util`` reads with ``getattr(spec, "util", None)``. The
    #: adapter did not carry it until 2026-10-06, so the getattr always came
    #: back None and every launch without an explicit util (``servedeck switch
    #: flashnext``, ``servedeck start``, reconcile) got the free-VRAM figure,
    #: 0.98 on an idle card, instead of Flash-Next's proven 0.96 -- and ran
    #: out of memory under load. The page's Apply path passed util explicitly,
    #: which is why only the CLI verbs showed it.
    util: float | None = None
    repo: str = ""
    host_ram_gib: int | None = None
    build_name: str = ""
    kv_cache_bytes_per_token: int | None = None

    @classmethod
    def from_model(cls, model: _models.Model, registry: _models.Registry) -> ModelSpecAdapter:
        """Resolve one registry model into a launchable spec.

        NOT named ``build``: that is the name of the field above, and a
        classmethod sharing a field's name becomes that field's default as far
        as ``dataclasses`` is concerned — every field after it then raises
        "non-default argument follows default argument" at import time.
        """
        ctx, error = 0, None
        if isinstance(model.ctx, int):
            ctx = model.ctx
        else:
            try:
                ctx = _models.native_ctx(model.repo)
            except _models.RegistryError as exc:
                error = str(exc)
        build = registry.builds.get(model.build)
        return cls(
            model=model,
            build=build,
            key=model.key,
            id=model.id,
            slot=model.slot,
            port=model.port,
            vram_mib=model.vram_mib,
            ctx_tokens=ctx,
            venv_bin=_build_venv_bin(build),
            ctx_error=error,
            util=model.util,
            repo=model.repo,
            host_ram_gib=model.host_ram_gib,
            build_name=model.build,
            kv_cache_bytes_per_token=model.kv_cache_bytes_per_token,
        )

    def served_names(self) -> list[str]:
        """A method, matching ``models.Model.served_names`` — one shape for
        "every name this model answers to", in the registry and in the
        supervisor's Protocol both."""
        return self.model.served_names()

    def render_argv(self, util: float, port: int) -> list[str]:
        if not self.ctx_tokens:
            raise _models.RegistryError(
                f"{self.key}: {self.ctx_error or 'no context length is known'}"
            )
        if self.build is None or not self.venv_bin:
            raise _models.RegistryError(
                f"{self.key}: build {self.model.build!r} is not in [builds], so "
                "there is no venv to launch from"
            )
        return _models.render_argv(
            self.model, str(Path(self.venv_bin) / "vllm"), util, self.ctx_tokens, port
        )

    def render_env(self) -> dict[str, str]:
        """The COMPLETE launch environment, including ``CUDA_HOME`` and a full
        ``PATH`` built from this model's build.

        A transient unit inherits the USER MANAGER's environment, never the
        caller's shell, so anything missing here is missing at boot — and
        FlashInfer's JIT needs nvcc/ptxas on ``PATH`` at *request* time, not
        only at process start.
        """
        if self.build is None:
            raise _models.RegistryError(
                f"{self.key}: build {self.model.build!r} is not in [builds], so "
                "CUDA_HOME and PATH cannot be derived"
            )
        return _models.render_env(self.model, self.build)


class _RegistryAdapter:
    """P1's ``Registry`` as P3's ``control.Registry`` Protocol.

    ``get`` for every keyed action, ``keys`` for port adoption only (see
    ``control.Registry``). There is still no ``models()``: nothing decides
    order here.
    """

    def __init__(self, registry: _models.Registry) -> None:
        self.registry = registry
        self.specs: dict[str, ModelSpecAdapter] = {
            key: ModelSpecAdapter.from_model(model, registry)
            for key, model in registry.models.items()
        }

    def get(self, key: str) -> ModelSpecAdapter:
        spec = self.specs.get(key)
        if spec is None:
            raise KeyError(key)
        return spec

    def keys(self) -> list[str]:
        return list(self.specs)


def _live_metrics_for_telemetry(rt: Runtime) -> dict[str, Any] | None:
    vllm = rt.state.get("vllm") if rt.state else None
    if not isinstance(vllm, dict) or not vllm.get("reachable"):
        return None
    return {
        "running": vllm.get("running"),
        "waiting": vllm.get("waiting"),
        "kv_usage_perc": vllm.get("kv_usage_perc"),
    }


def create_app(
    settings: _settings.Settings | None = None,
    *,
    registry: _models.Registry | None = None,
    control: Any | None = None,
    client: httpx.AsyncClient | None = None,
    gateway_transport: httpx.AsyncBaseTransport | None = None,
    reconcile: bool = True,
    poll: bool = True,
    telemetry: bool | None = None,
    allow_test_host: bool = False,
) -> FastAPI:
    """Build the ASGI app.

    ``reconcile``/``poll`` default on and are turned off by tests that want the
    routes without the background machinery. ``telemetry`` defaults to
    ``reconcile`` so production runs the GPU telemetry sampler and Xid watcher
    automatically while hermetic unit tests stay subprocess-free.
    """
    rt = build_runtime(settings, registry=registry, control=control, client=client)
    rt.reconcile_enabled = bool(reconcile)
    run_telemetry = reconcile if telemetry is None else telemetry

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _assert_bind_allowed(rt.settings)
        rt.hub.bind(asyncio.get_running_loop())
        tasks: list[asyncio.Task[Any]] = []
        sampler: Any | None = None
        watcher: Any | None = None
        if reconcile:
            rt.reconcile_pending = True
        # One synchronous refresh before anything serves, so the first request
        # sees the truth rather than an empty table that 503s every model.
        with contextlib.suppress(Exception):
            await asyncio.to_thread(rt.routes.refresh)
        if run_telemetry:
            try:
                built_sampler = await asyncio.to_thread(
                    lambda: _telemetry.Sampler(
                        state_dir=rt.settings.state_dir,
                        live_metrics_provider=lambda: _live_metrics_for_telemetry(rt),
                    )
                )
                built_sampler.start()
                sampler = built_sampler
            except Exception:  # noqa: BLE001 - telemetry must never block startup
                log.exception("failed to start GPU telemetry sampler")
                sampler = None
            try:
                watcher = _xid_watch.XidWatcher(state_dir=rt.settings.state_dir)
                watcher.start()
            except Exception:  # noqa: BLE001 - Xid watcher must never block startup
                log.exception("failed to start GPU Xid watcher")
                watcher = None
        if poll:
            tasks.append(asyncio.create_task(_poll_loop(rt), name="servedeck-poll"))
        if reconcile:
            tasks.append(asyncio.create_task(_reconcile_after_bind(rt), name="servedeck-reconcile"))
        try:
            yield
        finally:
            # Subscribers and blocking waits first: a generator parked on
            # queue.get() or a worker parked in wait_ready() is what made
            # shutdown take TimeoutStopSec.
            rt.hub.close()
            shutdown_fn = getattr(rt.control, "shutdown", None)
            if callable(shutdown_fn):
                with contextlib.suppress(Exception):
                    shutdown_fn()
            if sampler is not None:
                with contextlib.suppress(Exception):
                    await sampler.stop()
            if watcher is not None:
                with contextlib.suppress(Exception):
                    await watcher.stop()
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            await rt.client.aclose()
            gw_client = getattr(_app.state, "gateway_client", None)
            if gw_client is not None and getattr(_app.state, "gateway_owns_client", False):
                await gw_client.aclose()

    app = FastAPI(title="servedeck", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.rt = rt
    app.middleware("http")(_same_origin_only)
    # Registered after _same_origin_only so Starlette's LIFO stack runs it FIRST.
    app.middleware("http")(_make_security_guard(rt, allow_test_host=allow_test_host))

    gw = _gateway.build_router(rt.routes, transport=gateway_transport)
    app.state.gateway_client = getattr(gw, "gateway_client", None)
    app.state.gateway_owns_client = getattr(gw, "gateway_owns_client", False)
    _register_api(app, rt)
    # The gateway LAST: its `/v1/{path:path}` is a catch-all, and Starlette
    # matches in registration order, so a route registered after it is dead.
    app.include_router(gw)
    _register_page(app)
    return app


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------


def _register_api(app: FastAPI, rt: Runtime) -> None:
    @app.get("/auth/login")
    async def auth_login_page(request: Request) -> Response:
        if rt.settings.api_token is None or getattr(request.state, "authenticated", False):
            return RedirectResponse("/", status_code=303)
        return _render_login_html(request, status_code=200)

    @app.get("/api/auth/session")
    async def auth_session(request: Request) -> JSONResponse:
        token_required = rt.settings.api_token is not None
        authenticated = (not token_required) or bool(getattr(request.state, "authenticated", False))
        return JSONResponse(
            {
                "auth_required": token_required,
                "authenticated": authenticated,
                "csrf_token": getattr(request.state, "csrf_token", None),
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/auth/login")
    async def auth_login(request: Request) -> Response:
        ct = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        is_json = ct == "application/json"
        if rt.settings.api_token is None:
            if is_json:
                return JSONResponse(
                    {"ok": True, "auth_required": False, "csrf_token": None},
                    headers={"Cache-Control": "no-store"},
                )
            return RedirectResponse("/", status_code=303)

        client_key = request.client.host if request.client is not None else "unknown"
        if rt.sessions.is_rate_limited(client_key):
            if is_json:
                return JSONResponse(
                    {"error": "rate_limited"},
                    status_code=429,
                    headers={"Retry-After": "60", "Cache-Control": "no-store"},
                )
            resp = _render_login_html(
                request,
                status_code=429,
                error_message="Too many failed login attempts. Try again in 60 seconds.",
            )
            resp.headers["Retry-After"] = "60"
            return resp

        raw_body = await request.body()
        if len(raw_body) > _LOGIN_MAX_BODY_BYTES:
            return JSONResponse({"error": "payload_too_large"}, status_code=413)

        submitted_token: str | None = None
        if is_json:
            try:
                parsed = json.loads(raw_body or b"{}")
            except ValueError:
                return JSONResponse({"error": "invalid_json"}, status_code=400)
            if isinstance(parsed, dict) and isinstance(parsed.get("token"), str):
                submitted_token = parsed["token"]
        else:
            form = parse_qs(raw_body.decode("utf-8", errors="replace"), keep_blank_values=True)
            csrf_cookie = request.cookies.get(_LOGIN_CSRF_COOKIE, "")
            csrf_field = (form.get("csrf_token") or [""])[0]
            if not csrf_cookie or not csrf_field or not hmac.compare_digest(csrf_cookie, csrf_field):
                return JSONResponse({"error": "invalid_csrf"}, status_code=403)
            submitted_token = (form.get("token") or [""])[0]

        expected = rt.settings.api_token
        candidate_bytes = (submitted_token or "").encode("utf-8")
        if not submitted_token or not hmac.compare_digest(candidate_bytes, expected):
            rt.sessions.record_failure(client_key)
            if is_json:
                return _unauthorized_response()
            return _render_login_html(
                request,
                status_code=401,
                error_message="Invalid API token.",
                include_www_auth=True,
            )

        rt.sessions.clear_failures(client_key)
        # Rotate cleanly: revoke any prior session cookie carried on re-login.
        rt.sessions.revoke(_session_cookie_from(request))
        raw_sid, sess = rt.sessions.create()
        resp: Response
        if is_json:
            resp = JSONResponse(
                {"ok": True, "csrf_token": sess.csrf_token},
                headers={"Cache-Control": "no-store"},
            )
        else:
            resp = RedirectResponse("/", status_code=303, headers={"Cache-Control": "no-store"})
        _set_session_cookie(resp, request, raw_sid)
        resp.delete_cookie(_LOGIN_CSRF_COOKIE, path="/", secure=_is_https_request(request))
        return resp

    @app.post("/api/auth/logout")
    async def auth_logout(request: Request) -> JSONResponse:
        rt.sessions.revoke(_session_cookie_from(request))
        resp = JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})
        _clear_session_cookies(resp, request)
        return resp

    @app.api_route("/api/health", methods=["GET", "HEAD"])
    async def health(request: Request) -> dict[str, Any]:
        """Deliberately the cheapest possible answer: no systemd, no GPU, no
        registry walk. ``_reconcile_after_bind`` polls this to learn whether we
        won the port, and a health check that could itself fail would make the
        reconcile decision depend on something other than the bind."""
        if rt.settings.api_token is not None and not getattr(request.state, "authenticated", False):
            return {"ok": True}
        return {
            "ok": True,
            "service": "servedeck",
            "port": rt.settings.listen_port,
            "instance": rt.instance_id,
        }

    @app.get("/api/state")
    async def state() -> dict[str, Any]:
        fresh_fallback: dict[str, Any] | None = None
        if not rt.state or rt.state_epoch < rt.completed_mutation_epoch:
            async with rt._state_refresh_lock:
                for _ in range(3):
                    if rt.state and rt.state_epoch >= rt.completed_mutation_epoch:
                        break
                    epoch_before = rt.mutation_epoch
                    fresh = await build_state(rt)
                    fresh_fallback = fresh
                    if _install_state(rt, fresh, epoch_before):
                        break
        doc = (
            rt.state
            if (rt.state and rt.state_epoch >= rt.completed_mutation_epoch)
            else (fresh_fallback or rt.state)
        )
        if doc and doc.get("busy") != rt.busy:
            return {**doc, "busy": rt.busy}
        return doc

    @app.get("/api/models")
    async def api_models() -> dict[str, Any]:
        """The registry, joined with what is actually on disk.

        Two different questions share this route on purpose: "what can I run"
        is the registry, and "is it downloaded" is the hub cache. Separating
        them put the main-slot dropdown one round trip away from knowing
        whether the model it lists would have to download 90 GiB first.
        """
        entries = await asyncio.to_thread(_discovery.discover_models)
        by_repo = {e.repo_id: e for e in entries}
        live = rt.routes.live()
        legacy_rows = {
            r["key"]: r
            for r in _legacy.model_rows(
                rt.registry, entries, ctx_for=rt.routes.ctx_for,
                live_keys={k: bool(v.ready) for k, v in live.items()},
            )
        }
        registry_rows = []
        for key, model in rt.registry.models.items():
            entry = by_repo.get(model.repo)
            registry_rows.append(
                {
                    "key": key,
                    "id": model.id,
                    "repo": model.repo,
                    "slot": model.slot,
                    "build": model.build,
                    "on_disk": entry is not None and entry.servable,
                    "disk_gib": round(entry.disk_bytes / 1024**3, 2) if entry else None,
                    "reason": entry.reason if entry else "not in the local hub cache",
                    # v1 rail fields (legacy_page.model_rows), same row.
                    **{k: v for k, v in legacy_rows.get(key, {}).items()
                       if k not in ("key", "id", "repo", "slot", "build", "on_disk", "disk_gib", "reason")},
                }
            )
        return {
            "serving": next((r["name"] for r in legacy_rows.values() if r["serving"]), None),
            "disk": await asyncio.to_thread(_legacy.disk_payload, list(legacy_rows.values())),
            "models": registry_rows,
            "cache": [
                {
                    "repo_id": e.repo_id,
                    "servable": e.servable,
                    "disk_gib": round(e.disk_bytes / 1024**3, 2),
                    "arch": e.architectures0,
                    "in_registry": e.repo_id in {m.repo for m in rt.registry.models.values()},
                }
                for e in entries
            ],
        }

    @app.post("/api/models/{key}/start")
    async def start(key: str) -> JSONResponse:
        refusal = _precheck(rt, key, "start")
        if refusal is not None:
            return refusal
        mut_id = _claim(rt, "start", key, f"start {key}")

        def _do_start() -> Any:
            cb = _progress_publisher(rt.hub, key, rt.boot)
            if _accepts_kwarg(rt.control.start, "argv_overrides"):
                return rt.control.start(key, on_progress=cb, argv_overrides={})
            return rt.control.start(key, on_progress=cb)

        asyncio.create_task(
            _run_mutation(
                rt,
                f"start {key}",
                _do_start,
                action="start",
                key=key,
                mutation_id=mut_id,
            )
        )
        return _accepted("start", key)

    @app.post("/api/models/{key}/stop")
    async def stop(key: str) -> JSONResponse:
        refusal = _precheck(rt, key, "stop")
        if refusal is not None:
            return refusal
        mut_id = _claim(rt, "stop", key, f"stop {key}")
        asyncio.create_task(
            _run_mutation(
                rt,
                f"stop {key}",
                lambda: rt.control.stop(key),
                action="stop",
                key=key,
                mutation_id=mut_id,
            )
        )
        return _accepted("stop", key)

    @app.post("/api/models/{key}/abort")
    async def abort_model(key: str) -> JSONResponse:
        refusal = _precheck(rt, key, "abort")
        if refusal is not None:
            return refusal
        if rt.busy is None or rt.busy.get("key") != key or not _trigger_abort(rt, key):
            return _refusal(
                409,
                "not_booting",
                f"{key} is not booting; a serving model is stopped with /api/models/{key}/stop",
                key=key,
            )
        return JSONResponse({"accepted": True, "action": "abort", "model": key}, status_code=202)

    @app.post("/api/switch/{key}")
    async def switch(key: str) -> JSONResponse:
        refusal = _precheck(rt, key, "switch")
        if refusal is not None:
            return refusal
        mut_id = _claim(rt, "switch", key, f"switch {key}")

        def _do_switch() -> Any:
            cb = _progress_publisher(rt.hub, key, rt.boot)
            if _accepts_kwarg(rt.control.switch, "argv_overrides"):
                return rt.control.switch(key, on_progress=cb, argv_overrides={})
            return rt.control.switch(key, on_progress=cb)

        asyncio.create_task(
            _run_mutation(
                rt,
                f"switch {key}",
                _do_switch,
                action="switch",
                key=key,
                mutation_id=mut_id,
            )
        )
        return _accepted("switch", key)

    @app.post("/api/adopt")
    async def adopt() -> JSONResponse:
        if rt.busy is not None:
            return _refusal(409, "busy", f"servedeck is already running {rt.busy['label']}", busy=rt.busy)
        mut_id = _claim(rt, "adopt", "", "adopt")
        asyncio.create_task(
            _run_mutation(rt, "adopt", lambda: rt.control.adopt(), action="adopt", mutation_id=mut_id)
        )
        return _accepted("adopt", "")

    @app.get("/api/log/{key}")
    async def log_tail(key: str, lines: int = 80) -> JSONResponse:
        """``journalctl --user -u <unit> -n <lines>``.

        The journal outlives the unit (``--collect`` deletes the unit object,
        not its log), which is exactly why a failure report is built from this
        and not from ``Result=``."""
        if key not in rt.registry.models:
            return _refusal(404, "unknown_model", f"no model {key!r} in the registry")
        lines = max(1, min(int(lines), 1000))
        unit = f"{rt.settings.unit_prefix}{key}"
        tail = await asyncio.to_thread(_units.journal_tail, unit, lines)
        return JSONResponse({"key": key, "unit": unit, "lines": tail})

    @app.get("/api/wire")
    async def wire_diff() -> dict[str, Any]:
        return await asyncio.to_thread(_wire_payload, rt, False)

    @app.post("/api/wire/apply")
    async def wire_apply() -> dict[str, Any]:
        payload = await asyncio.to_thread(_wire_payload, rt, True)
        rt.hub.publish(
            "notice",
            {
                "level": "info",
                "reason": "wired",
                "message": "wire --apply: "
                + (", ".join(t["name"] for t in payload["targets"] if t["changed"]) or "no changes"),
            },
        )
        return payload

    @app.get("/api/doctor")
    async def doctor() -> dict[str, Any]:
        results = await asyncio.to_thread(_doctor.run_doctor, rt.settings.models_path)
        return {
            "ok": _doctor.all_ok(results),
            "checks": [{"name": r.name, "ok": r.ok, "detail": r.detail} for r in results],
        }

    @app.get("/api/events")
    async def events(request: Request) -> StreamingResponse:
        return StreamingResponse(
            _event_stream(rt, request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    _legacy.register(app, rt)

def _wire_payload(rt: Runtime, apply: bool) -> dict[str, Any]:
    """The dry-run diff for every client config, and optionally the write.

    Same code path either way — the diff shown is literally the diff applied,
    which is the property that makes an Apply button trustworthy.
    """
    resolve_ctx = _wire.make_default_ctx_resolver(rt.registry)
    targets = []
    for target in _wire.WIRE_TARGETS:
        before = _wire.read_existing(target.path)
        after = target.render(rt.registry, before, resolve_ctx=resolve_ctx)
        changed = before != after
        backup: str | None = None
        if changed and apply:
            backup_dir = rt.settings.state_dir / "backups" / date.today().isoformat()
            backup_path = _wire.write_backup(backup_dir, target.path, before)
            target.path.parent.mkdir(parents=True, exist_ok=True)
            target.path.write_text(after)
            backup = str(backup_path)
        targets.append(
            {
                "name": target.name,
                "path": str(target.path),
                "changed": changed,
                "diff": _wire.unified_diff(target.name, before, after) if changed else "",
                "backup": backup,
            }
        )
    return {"applied": apply, "targets": targets}


async def _event_stream(rt: Runtime, request: Request) -> AsyncIterator[bytes]:
    """One SSE connection.

    Opens with the current state and the recent notices, so a page that loads
    after everything interesting happened is not blank until the next change.
    Ends when the hub hands it the sentinel (shutdown) or the client goes away.
    """
    if rt.hub.closed:
        return
    sub = rt.hub.subscribe()
    try:
        if rt.hub.closed:
            return
        if rt.state:
            snap = {**rt.state, "busy": rt.busy} if rt.state.get("busy") != rt.busy else rt.state
            yield _frame("state", snap)
        for notice in rt.hub.recent_notices(50):
            # ``replay: true`` is not decoration. The page wants this backlog —
            # a page opened after a failure should still show the failure — but
            # a CLI watching for the end of the start IT just requested must
            # not stop on a "ready" from an hour ago. Without the flag,
            # `servedeck start` exits 0 the instant it connects, reporting the
            # previous boot's outcome as this one's.
            yield _frame("notice", {**notice["data"], "replay": True})
        while True:
            if rt.hub.closed or await request.is_disconnected():
                return
            try:
                event = await asyncio.wait_for(sub.queue.get(), timeout=KEEPALIVE_S)
            except asyncio.TimeoutError:
                yield b": keepalive\n\n"
                continue
            if event is None:  # shutdown sentinel
                return
            yield _frame(event["type"], event["data"])
    finally:
        rt.hub.unsubscribe(sub)


def _scrub_nonfinite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _scrub_nonfinite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_nonfinite(v) for v in value]
    if isinstance(value, tuple):
        return [_scrub_nonfinite(v) for v in value]
    return value


def _frame(event_type: str, data: Any) -> bytes:
    if event_type == "notice" and isinstance(data, dict):
        # The v1 page reads `body` and `code`; the v2 shape is `message` and
        # `reason`. The frame carries both names; the stored notice keeps one.
        data = {**data, "body": data.get("body", data.get("message")),
                "code": data.get("code", data.get("reason"))}
    clean = _scrub_nonfinite(data)
    return f"event: {event_type}\ndata: {json.dumps(clean, allow_nan=False, default=str)}\n\n".encode()


def _register_page(app: FastAPI) -> None:
    @app.get("/")
    async def index() -> Any:
        target = WEB / "index.html"
        if not target.is_file():  # pragma: no cover - only in a broken install
            return PlainTextResponse("servedeck: web/index.html is missing", status_code=500)
        return FileResponse(target)

    @app.get("/{asset:path}")
    async def asset(asset: str) -> Any:
        """Serve ``web/`` by explicit name.

        Registered after every API and gateway route, and resolved against
        ``WEB`` so a ``..`` cannot escape it. A StaticFiles mount would be
        shorter, but the previous app's catch-all was registered first and the
        mount it added later was never reached — an asset route that is dead
        and silent is worse than one written out.
        """
        candidate = (WEB / asset).resolve()
        if not str(candidate).startswith(str(WEB.resolve()) + "/") or not candidate.is_file():
            return PlainTextResponse("not found", status_code=404)
        return FileResponse(candidate)
