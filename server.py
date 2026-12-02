"""MCP server that lets Claude delegate prompts to Qwen 3.5 9B on the Jetson.

Features
- ask_qwen:    blocking call; returns the answer.
- submit_qwen: returns a job id at once; the answer is written to disk when ready.
               `python server.py wait <job_id>` blocks until then, so Claude can run it
               as a background command and get woken up when the answer arrives.
- Turn-taking: every request from this machine (all Claude sessions, agents and
               subagents) goes through one first-in-first-out queue, so agents wait
               their turn instead of hitting the Jetson in parallel.

Configuration via env:
  JETSON_QWEN_URL        base URL (default http://kuka-jetson.local:8080)
  JETSON_QWEN_FALLBACK   optional second base URL tried if the first can't connect
  JETSON_QWEN_KEY_FILE   file holding the API key (default ~/.config/jetson-qwen/api-key)
  JETSON_QWEN_MODEL      model alias (default qwen3.5-9b)
  JETSON_QWEN_STATE_DIR  queue + job results (default ~/.cache/jetson-qwen)

CLI:
  python server.py                     run the MCP server (stdio)
  python server.py wait <job_id> [--timeout SECONDS]
  python server.py queue               show who is waiting / running
"""

import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

import httpx

PRIMARY_URL = os.environ.get("JETSON_QWEN_URL", "http://kuka-jetson.local:8080").rstrip("/")
FALLBACK_URL = os.environ.get("JETSON_QWEN_FALLBACK", "").rstrip("/")
KEY_FILE = Path(os.environ.get("JETSON_QWEN_KEY_FILE", Path.home() / ".config" / "jetson-qwen" / "api-key"))
MODEL = os.environ.get("JETSON_QWEN_MODEL", "qwen3.5-9b")
STATE_DIR = Path(os.environ.get("JETSON_QWEN_STATE_DIR", Path.home() / ".cache" / "jetson-qwen"))
QUEUE_DIR = STATE_DIR / "queue"
JOBS_DIR = STATE_DIR / "jobs"

HEARTBEAT_S = 2.0  # live queue tickets / jobs are touched this often
STALE_S = 30.0  # a ticket not touched for this long belongs to a dead process
ORPHAN_S = 60.0  # an unfinished job not touched for this long was abandoned
JOB_RETENTION_S = 7 * 24 * 3600

# Prefill of long prompts on an Orin Nano can take a while; generation is ~12-13 tok/s.
TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=60.0, pool=10.0)

SELF_CMD = f'"{Path(sys.executable).as_posix()}" "{Path(__file__).resolve().as_posix()}"'


# ---------------------------------------------------------------- HTTP

def _api_key() -> str:
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise RuntimeError(f"Cannot read API key file {KEY_FILE}: {e}") from e


async def _request(method: str, path: str, *, auth: bool = True, **kwargs) -> httpx.Response:
    """Send a request, retrying on connection errors and falling back to the second URL."""
    headers = {"Authorization": f"Bearer {_api_key()}"} if auth else {}
    bases = [PRIMARY_URL] + ([FALLBACK_URL] if FALLBACK_URL else [])
    last_err: Exception | None = None
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        for base in bases:
            for _ in range(3):  # mDNS (.local) resolution on Windows fails intermittently
                try:
                    return await client.request(method, base + path, headers=headers, **kwargs)
                except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                    last_err = e
                    await asyncio.sleep(0.5)
    raise RuntimeError(f"Could not reach the Jetson llama-server ({', '.join(bases)}): {last_err}")


async def _stream_chat(body: dict, on_tokens=None) -> dict:
    """POST a streaming chat completion and collect it.

    Streaming keeps bytes flowing, so a proxy in front of the server (e.g. a Cloudflare
    tunnel) doesn't time out on long answers. Retries only while nothing was sent yet.
    Returns {"text", "finish_reason", "usage", "timings"}; raises RuntimeError on failure.
    """
    headers = {"Authorization": f"Bearer {_api_key()}"}
    body = {**body, "stream": True, "stream_options": {"include_usage": True}, "return_progress": True}
    bases = [PRIMARY_URL] + ([FALLBACK_URL] if FALLBACK_URL else [])
    last_err: Exception | None = None
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        for base in bases:
            for _ in range(3):  # mDNS (.local) resolution on Windows fails intermittently
                try:
                    async with client.stream("POST", base + "/v1/chat/completions",
                                             headers=headers, json=body) as r:
                        return await _read_stream(r, on_tokens)
                except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                    last_err = e
                    await asyncio.sleep(0.5)
    raise RuntimeError(f"Could not reach the Jetson llama-server ({', '.join(bases)}): {last_err}")


async def _read_stream(r: httpx.Response, on_tokens=None) -> dict:
    if r.status_code != 200:
        text = (await r.aread()).decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {r.status_code} from Jetson llama-server: {text[:500]}")
    parts: list[str] = []
    out: dict = {"finish_reason": None, "usage": {}, "timings": {}}
    finished = False
    async for line in r.aiter_lines():
        if not line.startswith("data:"):  # blank lines and ":" keep-alive pings
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            finished = True
            break
        ev = json.loads(payload)
        if "error" in ev:
            raise RuntimeError(f"Jetson llama-server error: {json.dumps(ev['error'])[:500]}")
        out["usage"] = ev.get("usage") or out["usage"]
        out["timings"] = ev.get("timings") or out["timings"]
        for choice in ev.get("choices") or []:
            chunk = (choice.get("delta") or {}).get("content")
            if chunk:
                parts.append(chunk)
                if on_tokens:
                    on_tokens(len(parts))
            out["finish_reason"] = choice.get("finish_reason") or out["finish_reason"]
    if not finished and not out["finish_reason"]:
        raise RuntimeError(f"Connection closed before the answer finished ({len(parts)} chunks received)")
    out["text"] = "".join(parts)
    return out


# ---------------------------------------------------------------- files

def _write_json(path: Path, data: dict) -> None:
    """Atomic write; retries because Windows refuses to replace a file someone is reading."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for _ in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)


def _read_json(path: Path) -> dict | None:
    for _ in range(50):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (PermissionError, json.JSONDecodeError):
            time.sleep(0.05)
    return None


def _touch(path: Path) -> None:
    try:
        os.utime(path)
    except OSError:
        pass


def _age(path: Path) -> float:
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return float("inf")


# ---------------------------------------------------------------- FIFO turn queue

def _live_tickets() -> list[Path]:
    """Queue tickets in arrival order, after removing ones whose owner died."""
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    live = []
    for p in sorted(QUEUE_DIR.glob("*.ticket")):
        if _age(p) > STALE_S:
            p.unlink(missing_ok=True)
        else:
            live.append(p)
    return live


class Turn:
    """Cross-process FIFO lock: one request to the Jetson at a time from this machine.

    Each waiter drops a ticket file named by its arrival time and keeps touching it
    (heartbeat). The oldest live ticket holds the turn. Tickets of crashed processes
    go stale and are skipped, so a dead agent can't block the queue.
    """

    def __init__(self, label: str):
        self.label = label
        self.path = QUEUE_DIR / f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}.ticket"
        self._hb: asyncio.Task | None = None

    def _write(self, state: str) -> None:
        _write_json(self.path, {"label": self.label, "pid": os.getpid(), "state": state,
                                "since": time.strftime("%H:%M:%S")})

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(HEARTBEAT_S)
            if self.path.exists():
                _touch(self.path)
            else:  # removed as stale (e.g. laptop slept): re-create, same name keeps our place
                self._write("waiting")

    async def acquire(self, on_wait=None) -> float:
        """Wait for our turn; returns seconds waited. on_wait(position, ahead) is awaited on change."""
        QUEUE_DIR.mkdir(parents=True, exist_ok=True)
        self._write("waiting")
        self._hb = asyncio.create_task(self._heartbeat())
        t0, last_pos = time.monotonic(), None
        while True:
            live = _live_tickets()
            if self.path not in live:
                self._write("waiting")
                continue
            pos = live.index(self.path)
            if pos == 0:
                self._write("running")
                return time.monotonic() - t0
            if pos != last_pos and on_wait:
                ahead = [(_read_json(p) or {}).get("label", "?") for p in live[:pos]]
                await on_wait(pos, ahead)
            last_pos = pos
            await asyncio.sleep(0.5)

    def release(self) -> None:
        if self._hb:
            self._hb.cancel()
        self.path.unlink(missing_ok=True)


# ---------------------------------------------------------------- core call

async def _run(prompt: str, system: str, max_tokens: int, temperature: float, label: str,
               notify=None, on_start=None) -> dict:
    """Queue for the turn, call the model, return a result dict (never raises)."""
    async def say(msg: str):
        if notify:
            try:
                await notify(msg)
            except Exception:
                pass

    turn = Turn(label)
    try:
        waited = await turn.acquire(
            on_wait=lambda pos, ahead: say(f"waiting for turn: {pos} ahead ({', '.join(ahead)})"))
        if on_start:
            on_start()
        await say("generating on Jetson")
        body = {
            "model": MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        t0 = time.monotonic()
        count = 0

        def on_tokens(n: int):
            nonlocal count
            count = n

        req = asyncio.create_task(_stream_chat(body, on_tokens))
        try:
            while not req.done():  # progress pings keep the client informed during long generations
                await asyncio.wait({req}, timeout=5)
                if not req.done():
                    await say(f"generating on Jetson, {time.monotonic() - t0:.0f}s"
                              + (f", ~{count} tokens" if count else ", reading prompt"))
        finally:
            req.cancel()  # no effect if finished; otherwise stops the Jetson generating for nobody
        data = req.result()
        elapsed = time.monotonic() - t0
    except Exception as e:
        return {"status": "error", "error": str(e) or type(e).__name__}
    finally:
        turn.release()

    u = data["usage"]
    tps = data["timings"].get("predicted_per_second")
    stats = (f"[qwen3.5-9b on Jetson: {u.get('prompt_tokens', '?')} prompt + "
             f"{u.get('completion_tokens', '?')} output tokens, {elapsed:.1f}s"
             + (f", {tps:.1f} tok/s" if tps else "")
             + (f", waited {waited:.0f}s for turn" if waited >= 1 else "")
             + (", stopped at max_tokens" if data["finish_reason"] == "length" else "") + "]")
    return {"status": "done", "text": data["text"], "stats": stats}


def _format(res: dict) -> str:
    if res.get("status") == "done":
        return f"{res['text']}\n\n{res['stats']}"
    return f"ERROR: {res.get('error', res)}"


# ---------------------------------------------------------------- jobs (async + wake-up)

_tasks: dict[str, asyncio.Task] = {}


def _job_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def _cleanup_old_jobs() -> None:
    if JOBS_DIR.exists():
        for p in JOBS_DIR.glob("*.json"):
            if _age(p) > JOB_RETENTION_S:
                p.unlink(missing_ok=True)


async def _job_worker(job: dict, prompt: str, system: str, max_tokens: int, temperature: float):
    path = _job_path(job["id"])

    async def heartbeat():
        while True:
            await asyncio.sleep(HEARTBEAT_S)
            _touch(path)

    def started():
        job.update(status="running", started=time.strftime("%H:%M:%S"))
        _write_json(path, job)

    hb = asyncio.create_task(heartbeat())
    try:
        res = await _run(prompt, system, max_tokens, temperature, job["label"], on_start=started)
    finally:
        hb.cancel()
    job.update(res, finished=time.strftime("%H:%M:%S"))
    _write_json(path, job)
    _tasks.pop(job["id"], None)


# ---------------------------------------------------------------- MCP tools

def build_server():
    from mcp.server.mcpserver import Context, MCPServer

    mcp = MCPServer(
        "jetson-qwen",
        instructions=(
            "Delegates self-contained prompts to a small local LLM (Qwen 3.5 9B, ~12 tok/s) on the "
            "user's Jetson. Requests from all agents on this machine are served one at a time in "
            "arrival order. For long jobs use submit_qwen, then run the returned wait command as a "
            "background shell command so you are notified when the answer is ready."
        ),
    )

    common_doc = (
        "The model sees only `prompt` (no conversation history, no file access), so include all "
        "needed context. It is a small 9B model and much slower than you: verify its output. "
        "`agent` is a short name shown in the queue (e.g. 'reviewer-2'). Calls from several "
        "agents/sessions are served one at a time in arrival order (FIFO); a call waits for its turn."
    )

    @mcp.tool(description=(
        "Ask Qwen 3.5 9B on the Jetson and wait for the answer (blocking). Good for short tasks: "
        "summaries, extraction, rewording, boilerplate, small snippets. " + common_doc))
    async def ask_qwen(prompt: str, ctx: Context, system: str = "You are a concise, accurate assistant.",
                       max_tokens: int = 1024, temperature: float = 0.3, agent: str = "") -> str:
        step = 0

        async def notify(msg: str):
            nonlocal step
            step += 1
            await ctx.report_progress(step, None, msg)

        res = await _run(prompt, system, max_tokens, temperature, agent or "ask_qwen", notify=notify)
        return _format(res)

    @mcp.tool(description=(
        "Queue a prompt for Qwen 3.5 9B on the Jetson and return immediately with a job id, so you "
        "can keep working. To be woken up when it finishes, run the returned `wait` command as a "
        "BACKGROUND shell command (Bash with run_in_background); it exits and prints the answer when "
        "ready. Or call qwen_result(job_id). " + common_doc))
    async def submit_qwen(prompt: str, system: str = "You are a concise, accurate assistant.",
                          max_tokens: int = 1024, temperature: float = 0.3, agent: str = "") -> str:
        job_id = uuid.uuid4().hex[:10]
        job = {"id": job_id, "label": agent or f"job-{job_id[:4]}", "status": "queued",
               "created": time.strftime("%H:%M:%S")}
        _write_json(_job_path(job_id), job)
        _tasks[job_id] = asyncio.create_task(_job_worker(job, prompt, system, max_tokens, temperature))
        ahead = len(_live_tickets())
        return (f"job_id: {job_id} (queued, {ahead} request(s) ahead or running)\n"
                f"Wake-up command (run in background):\n  {SELF_CMD} wait {job_id}\n"
                f"Or poll: qwen_result(job_id=\"{job_id}\", wait_seconds=60)")

    @mcp.tool(description=(
        "Get the status/answer of a submit_qwen job. wait_seconds (0-600) blocks up to that long "
        "for it to finish."))
    async def qwen_result(job_id: str, wait_seconds: int = 0) -> str:
        deadline = time.monotonic() + max(0, min(wait_seconds, 600))
        while True:
            job = _read_json(_job_path(job_id))
            if job is None:
                return f"No job {job_id} (unknown, or older than 7 days)."
            if job["status"] in ("done", "error"):
                return _format(job)
            if time.monotonic() >= deadline:
                return f"job {job_id}: {job['status']} (label {job['label']}, created {job['created']})"
            await asyncio.sleep(1)

    @mcp.tool(description="Show the turn queue (who is running/waiting) and recent jobs from this machine.")
    async def qwen_queue() -> str:
        return _queue_report()

    @mcp.tool(description="Check whether the Jetson llama-server is up and which model/context it serves.")
    async def qwen_status() -> str:
        try:
            h = await _request("GET", "/health", auth=False)
        except RuntimeError as e:
            return str(e)
        if h.status_code != 200:
            return f"llama-server not ready: HTTP {h.status_code} {h.text[:200]}"
        p = await _request("GET", "/props")
        if p.status_code != 200:
            return f"healthy, but /props returned HTTP {p.status_code}"
        props = p.json()
        gen = props.get("default_generation_settings", {})
        return (f"healthy at {PRIMARY_URL}; model={props.get('model_alias') or props.get('model_path')}; "
                f"n_ctx={gen.get('n_ctx')}; slots={props.get('total_slots')}; "
                f"local queue: {len(_live_tickets())}")

    return mcp


def _queue_report() -> str:
    lines = []
    for i, p in enumerate(_live_tickets()):
        t = _read_json(p) or {}
        lines.append(f"{i}. {t.get('label', '?')} - {'running' if i == 0 else 'waiting'} since {t.get('since', '?')}")
    out = "Queue:\n" + ("\n".join(lines) if lines else "  (empty)")
    if JOBS_DIR.exists():
        recent = sorted(JOBS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]
        jl = []
        for p in recent:
            j = _read_json(p) or {}
            jl.append(f"  {j.get('id')} {j.get('label')} {j.get('status')} created {j.get('created')}")
        if jl:
            out += "\nRecent jobs:\n" + "\n".join(jl)
    return out


# ---------------------------------------------------------------- CLI

def _cli_wait(job_id: str, timeout: float) -> int:
    path = _job_path(job_id)
    deadline = time.monotonic() + timeout
    while True:
        job = _read_json(path)
        if job is None:
            print(f"No job {job_id}.")
            return 2
        if job["status"] in ("done", "error"):
            print(f"[jetson-qwen job {job_id} ({job['label']}) finished]")
            print(_format(job))
            return 0 if job["status"] == "done" else 1
        if _age(path) > ORPHAN_S:
            print(f"Job {job_id} was abandoned (its Claude session / MCP server stopped). Resubmit it.")
            return 3
        if time.monotonic() > deadline:
            print(f"Timed out after {timeout:.0f}s; job {job_id} is still {job['status']}.")
            return 4
        time.sleep(1)


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "wait":
        if len(args) < 2:
            sys.exit("usage: server.py wait <job_id> [--timeout SECONDS]")
        timeout = float(args[args.index("--timeout") + 1]) if "--timeout" in args else 3600.0
        sys.exit(_cli_wait(args[1], timeout))
    if args and args[0] == "queue":
        print(_queue_report())
        return
    _cleanup_old_jobs()
    build_server().run()


if __name__ == "__main__":
    main()
