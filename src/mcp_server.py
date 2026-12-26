"""PadhaiPal MCP server (Model Context Protocol, spec 2025-11-25+, Streamable HTTP).

This is the Alexa+ track's required technology: a self-hosted MCP server that
an Alexa+ Agent Skill / integration can call. Each tool is a thin wrapper over
src/agent.py — the same brain the web demo uses.

The simulated Alexa+ web experience is registered on the SAME app via
@mcp.custom_route (the SDK's supported pattern), so there is exactly one
Starlette app and one lifespan — no sub-app mounting issues.

Run everything (web demo at /, MCP at /mcp):
    LLM_PROVIDER=mock uvicorn src.web_app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections import defaultdict, deque
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from starlette.concurrency import run_in_threadpool

from . import agent, config, llm, rag, session_store

WEB_DIR = Path(__file__).resolve().parents[1] / "web"

MAX_MESSAGE_CHARS = 2000
MAX_BODY_BYTES = 16384
RATE_LIMITS = {"chat": 20, "connect": 5, "notes": 10, "session": 30,
               "session_create": 10, "api": 30}
_hits: dict[tuple[str, str], deque] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    if config.TRUST_PROXY:
        xff = request.headers.get("x-forwarded-for", "")
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if parts:
            return parts[-1][:64]  # rightmost hop appended by trusted proxy
    return request.client.host if request.client else "unknown"


def _rate_limited(request: Request, bucket: str = "chat") -> bool:
    now = time.monotonic()
    if len(_hits) > 5000:  # prune stale buckets
        for key in [k for k, q in _hits.items() if not q or now - q[-1] > 60]:
            del _hits[key]
    q = _hits[(bucket, _client_ip(request))]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMITS.get(bucket, 20):
        return True
    q.append(now)
    return False


def _too_many() -> JSONResponse:
    return JSONResponse({"error": "too many requests, slow down"},
                        status_code=429, headers={"Retry-After": "60"})


async def _read_body_capped(request: Request, cap: int) -> bytes | None:
    """Reject on Content-Length first, then stream with a hard cap (H2)."""
    length = request.headers.get("content-length")
    if length is not None:
        try:
            if int(length) > cap:
                return None
        except ValueError:
            return None
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > cap:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _origin_ok(request: Request) -> bool:
    origin = request.headers.get("origin")
    if not origin:
        return True
    host = request.headers.get("host", "")
    return origin.split("://", 1)[-1].split("/")[0] == host

def _clean_text(value, limit=MAX_MESSAGE_CHARS):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value[:limit] if value else None


mcp = MCPServer(
    "padhaipal",
    instructions=(
        "PadhaiPal is a Hinglish study companion. It answers questions, "
        "explains concepts, and quizzes students using their own study notes."
    ),
)


# ---------------------------------------------------------------- MCP tools
@mcp.tool(description="Answer a study question in Hinglish using the student's notes (RAG).")
def ask_concept(question: str) -> str:
    q = _clean_text(question)
    if not q:
        return json.dumps({"error": "question is empty or invalid"})
    return json.dumps(agent.answer_question(q), ensure_ascii=False)


@mcp.tool(description="Explain a concept simply in Hinglish with a real-life example and exam tip.")
def explain_hinglish(topic: str) -> str:
    t = _clean_text(topic)
    if not t:
        return json.dumps({"error": "topic is empty or invalid"})
    return json.dumps(agent.explain_hinglish(t), ensure_ascii=False)


@mcp.tool(description="Generate 1-5 multiple-choice quiz questions on a topic (JSON).")
def quiz_me(topic: str, n: int = 3) -> str:
    t = _clean_text(topic)
    if not t:
        return json.dumps({"error": "topic is empty or invalid"})
    return json.dumps(agent.quiz_me(t, max(1, min(int(n), 5))), ensure_ascii=False)


@mcp.tool(description="Generate 1-8 Q/A flashcards on a topic (JSON).")
def make_flashcards(topic: str, n: int = 5) -> str:
    t = _clean_text(topic)
    if not t:
        return json.dumps({"error": "topic is empty or invalid"})
    return json.dumps(agent.make_flashcards(t, max(1, min(int(n), 8))), ensure_ascii=False)


@mcp.tool(description="Return the raw study-note sources matching a topic (no LLM call).")
def cite_sources(topic: str) -> str:
    t = _clean_text(topic)
    if not t:
        return json.dumps({"error": "topic is empty or invalid"})
    return json.dumps(agent.cite_sources(t), ensure_ascii=False)


# ------------------------------------------------- simulated Alexa+ web demo
@mcp.custom_route("/", methods=["GET"])
async def index(request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@mcp.custom_route("/api/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    return JSONResponse(agent.health())


@mcp.custom_route("/api/chat", methods=["POST"])
async def chat(request: Request) -> JSONResponse:
    if _rate_limited(request, "chat"):
        return _too_many()
    raw = await _read_body_capped(request, MAX_BODY_BYTES)
    if raw is None:
        return JSONResponse({"error": "request too large"}, status_code=413)
    try:
        body = json.loads(raw)
    except Exception:
        return JSONResponse({"error": "expected JSON body"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "expected JSON object"}, status_code=400)
    message = _clean_text(body.get("message"))
    if not message:
        return JSONResponse({"error": "message is empty or invalid"}, status_code=400)
    mode = body.get("mode", "ask")
    if mode not in ("ask", "explain", "quiz", "flashcards"):
        return JSONResponse({"error": "invalid mode"}, status_code=400)
    n_raw = body.get("n", 3)
    if isinstance(n_raw, bool) or not isinstance(n_raw, int):
        return JSONResponse({"error": "n must be an integer"}, status_code=400)
    source = body.get("source", "both")
    if source not in ("builtin", "mine", "both"):
        return JSONResponse({"error": "invalid source"}, status_code=400)
    sess = _session(request)
    if source == "mine" and not (sess is not None and sess.notes):
        return JSONResponse({"error": "add your notes first, or choose built-in notes"}, status_code=400)
    llm_obj = _resolve_llm(sess)
    if llm_obj is None:
        return JSONResponse(
            {"error": "connect your own API key above to get answers"},
            status_code=400)
    query = f"what is {message} explain simply with example" if mode == "explain" else message

    def _pipeline():  # sync TF-IDF + LLM off the event loop (H3)
        hits = _hits_for(sess, source, query)
        if mode == "explain":
            return agent.explain_hinglish(message, llm_obj=llm_obj, hits=hits)
        if mode == "quiz":
            return agent.quiz_me(message, n=max(1, min(n_raw, 5)), llm_obj=llm_obj, hits=hits)
        if mode == "flashcards":
            return agent.make_flashcards(message, n=max(1, min(n_raw, 8)), llm_obj=llm_obj, hits=hits)
        return agent.answer_question(message, llm_obj=llm_obj, hits=hits)

    try:
        result = await asyncio.wait_for(run_in_threadpool(_pipeline), timeout=30)
    except asyncio.TimeoutError:
        return JSONResponse({"error": "jawab mein bahut time lag gaya, retry karo"}, status_code=504)
    except Exception:
        return JSONResponse({"error": "something went wrong, try again"}, status_code=500)
    return JSONResponse(result)


# ------------------------------------------------- BYOK + user notes (web)
SESSION_COOKIE = "padhaipal_session"
MAX_NOTES_BODY_BYTES = 2_400_000


def _session(request: Request):
    return session_store.get(request.cookies.get(SESSION_COOKIE))


def _ensure_session(request: Request):
    sess = _session(request)
    if sess is not None:
        return request.cookies.get(SESSION_COOKIE), sess, False
    if _rate_limited(request, "session_create"):
        return None, None, False
    sid, sess = session_store.create()
    return sid, sess, True


def _with_cookie(resp: JSONResponse, request: Request, sid: str, is_new: bool):
    if is_new:
        secure = config.FORCE_SECURE_COOKIE or request.url.scheme == "https" or (
            config.TRUST_PROXY
            and request.headers.get("x-forwarded-proto") == "https")
        resp.set_cookie(SESSION_COOKIE, sid, max_age=session_store.SESSION_TTL_SECONDS,
                        httponly=True, samesite="lax", secure=secure, path="/")
    return resp


def _resolve_llm(sess):
    """User's own key wins; else server env key / mock; else None (BYOK needed)."""
    if sess is not None and sess.api_key and sess.provider:
        return llm.make_llm(sess.provider, sess.api_key)
    if config.LLM_PROVIDER == "mock":
        return llm.get_llm()
    server_key = {"gemini": config.GEMINI_API_KEY, "groq": config.GROQ_API_KEY,
                  "openrouter": config.OPENROUTER_API_KEY}.get(config.LLM_PROVIDER)
    if server_key or config.LLM_PROVIDER == "bedrock":
        return llm.get_llm()
    return None


def _hits_for(sess, source: str, query: str):
    hits = []
    if source in ("builtin", "both"):
        hits += rag.retrieve(query)
    if source in ("mine", "both") and sess is not None and sess.notes:
        if sess.notes_index is None:
            sess.notes_index = rag.build_index_from_texts(sess.notes)
        hits += rag.retrieve_from(sess.notes_index, query)
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[: config.TOP_K]


@mcp.custom_route("/api/session", methods=["GET"])
async def session_info(request: Request) -> JSONResponse:
    if _rate_limited(request, "session"):
        return _too_many()
    sess = _session(request)
    if sess is None:
        return JSONResponse({"connected": False, "provider": None, "masked_key": None,
                             "notes": [], "notes_bytes": 0})
    return JSONResponse({
        "connected": bool(sess.api_key), "provider": sess.provider,
        "masked_key": sess.masked_key(),
        "notes": [n for n, _ in sess.notes], "notes_bytes": sess.notes_bytes,
        "notes_detail": _notes_detail(sess),
    })


@mcp.custom_route("/api/connect", methods=["POST"])
async def connect_key(request: Request) -> JSONResponse:
    if not _origin_ok(request):
        return JSONResponse({"error": "bad origin"}, status_code=403)
    if _rate_limited(request, "connect"):
        return _too_many()
    raw = await _read_body_capped(request, MAX_BODY_BYTES)
    if raw is None:
        return JSONResponse({"error": "request too large"}, status_code=413)
    try:
        body = json.loads(raw)
    except Exception:
        return JSONResponse({"error": "expected JSON body"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "expected JSON object"}, status_code=400)
    provider = body.get("provider")
    api_key = body.get("api_key")
    allowed = ("gemini", "groq", "openrouter", "mock") if config.LLM_PROVIDER == "mock" else ("gemini", "groq", "openrouter")
    if provider not in allowed or not isinstance(api_key, str):
        return JSONResponse({"error": "choose a provider and paste your API key"}, status_code=400)
    ok, msg = await run_in_threadpool(llm.validate_key, provider, api_key.strip())
    if not ok:
        # Never echo or log the key; map to a status the UI can explain.
        code = 401 if msg.startswith("rejected") else 429 if msg.startswith("quota") else 502
        return JSONResponse({"error": msg.split(": ", 1)[-1]}, status_code=code)
    sid, sess, is_new = _ensure_session(request)
    if sess is None:
        return _too_many()
    sess.provider = provider
    sess.api_key = api_key.strip()  # server memory only, session expiry applies
    resp = JSONResponse({"connected": True, "provider": provider,
                         "masked_key": sess.masked_key()})
    return _with_cookie(resp, request, sid, is_new)


@mcp.custom_route("/api/disconnect", methods=["POST"])
async def disconnect_key(request: Request) -> JSONResponse:
    if not _origin_ok(request):
        return JSONResponse({"error": "bad origin"}, status_code=403)
    sess = _session(request)
    if sess is not None:
        sess.api_key = None
        sess.provider = None
    return JSONResponse({"connected": False})


@mcp.custom_route("/api/notes", methods=["POST"])
async def add_notes(request: Request) -> JSONResponse:
    if not _origin_ok(request):
        return JSONResponse({"error": "bad origin"}, status_code=403)
    if _rate_limited(request, "notes"):
        return _too_many()
    raw = await _read_body_capped(request, MAX_NOTES_BODY_BYTES)
    if raw is None:
        return JSONResponse({"error": "notes too large (max 2 MB total)"}, status_code=413)
    try:
        body = json.loads(raw)
    except Exception:
        return JSONResponse({"error": "expected JSON body"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "expected JSON object"}, status_code=400)
    files = body.get("files")
    if files is None and isinstance(body.get("text"), str):
        files = [{"name": body.get("name") or "my-notes.md", "text": body["text"]}]
    if not isinstance(files, list) or not files:
        return JSONResponse({"error": "add at least one .md/.txt note"}, status_code=400)
    sid, sess, is_new = _ensure_session(request)
    if sess is None:
        return _too_many()
    if len(sess.notes) + len(files) > session_store.MAX_NOTE_FILES:
        return JSONResponse({"error": "max 20 note files per session"}, status_code=400)
    cleaned = []
    total = sess.notes_bytes
    for f in files:
        if not isinstance(f, dict) or not isinstance(f.get("text"), str) \
                or not isinstance(f.get("name"), str):
            return JSONResponse({"error": "each note needs a name and text"}, status_code=400)
        name = re.sub(r"[^\w .()\-]", "", Path(f["name"]).name).strip()[:120]
        if not name:
            name = "note.md"
        if not name.lower().endswith((".md", ".txt")):
            return JSONResponse({"error": "only .md and .txt notes are allowed"}, status_code=400)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u202a-\u202e\u2066-\u2069]", "", f["text"])
        text = re.sub(r"</?excerpts>", "", text, flags=re.I)
        size = len(text.encode("utf-8", "ignore"))
        if size == 0 or size > session_store.MAX_NOTE_FILE_BYTES:
            return JSONResponse({"error": "each note must be 1 byte to 512 KB"}, status_code=400)
        total += size
        if total > session_store.MAX_NOTES_TOTAL_BYTES:
            return JSONResponse({"error": "notes too large (max 2 MB total)"}, status_code=413)
        cleaned.append((name, text))
    if session_store.global_notes_bytes() + sum(
            len(t.encode("utf-8", "ignore")) for _, t in cleaned) \
            > session_store.MAX_GLOBAL_NOTES_BYTES:
        return JSONResponse({"error": "server notes storage full, try later"}, status_code=507)
    sess.notes.extend(cleaned)
    sess.notes_meta.extend(
        {"name": n, "bytes": len(t.encode("utf-8", "ignore")),
         "chunks": len(rag._chunk_markdown(t))} for n, t in cleaned)
    sess.notes_index = None  # rebuild lazily on next question
    resp = JSONResponse({"notes": [n for n, _ in sess.notes],
                         "notes_bytes": sess.notes_bytes,
                         "notes_detail": _notes_detail(sess)})
    return _with_cookie(resp, request, sid, is_new)


def _notes_detail(sess):
    return list(sess.notes_meta)


@mcp.custom_route("/api/notes/{idx:int}", methods=["DELETE"])
async def remove_note(request: Request) -> JSONResponse:
    sess = _session(request)
    idx = request.path_params.get("idx", -1)
    if not _origin_ok(request):
        return JSONResponse({"error": "bad origin"}, status_code=403)
    if sess is not None and 0 <= idx < len(sess.notes):
        del sess.notes[idx]
        if idx < len(sess.notes_meta):
            del sess.notes_meta[idx]
        sess.notes_index = None
    notes = [n for n, _ in sess.notes] if sess else []
    return JSONResponse({"notes": notes,
                         "notes_bytes": sess.notes_bytes if sess else 0,
                         "notes_detail": _notes_detail(sess) if sess else []})


@mcp.custom_route("/api/notes", methods=["DELETE"])
async def clear_notes(request: Request) -> JSONResponse:
    if not _origin_ok(request):
        return JSONResponse({"error": "bad origin"}, status_code=403)
    sess = _session(request)
    if sess is not None:
        sess.notes = []
        sess.notes_meta = []
        sess.notes_index = None
    return JSONResponse({"notes": [], "notes_bytes": 0})



class SecurityHeaders(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        resp = await call_next(request)
        if request.url.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "connect-src 'self'; frame-ancestors 'none'"
        )
        return resp

def build_app():
    """Web app; MCP transport is not mounted at all unless ENABLE_MCP=1.

    When MCP is off there is no /mcp route in any spelling (//mcp, /mcp/,
    encoded variants all 404) because the transport never enters the app.
    """
    if config.ENABLE_MCP:
        app = mcp.streamable_http_app()
    else:
        app = Starlette(routes=[
            Route("/", index, methods=["GET"]),
            Route("/api/health", health, methods=["GET"]),
            Route("/api/chat", chat, methods=["POST"]),
            Route("/api/session", session_info, methods=["GET"]),
            Route("/api/connect", connect_key, methods=["POST"]),
            Route("/api/disconnect", disconnect_key, methods=["POST"]),
            Route("/api/notes", add_notes, methods=["POST"]),
            Route("/api/notes/{idx:int}", remove_note, methods=["DELETE"]),
            Route("/api/notes", clear_notes, methods=["DELETE"]),
        ])
    app.add_middleware(SecurityHeaders)
    return app
