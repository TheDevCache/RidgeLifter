"""Background jobs (v6 2.3, specified in the design notes): a long tool call (bake, export, a big analysis) runs in a thread with an id, a progress figure and a heartbeat, and the
call that started it returns at once, so nothing waits for a 60 s timeout. job_status shows progress; cancel_job stops it at the next checkpoint (a finishing stage,
a layer of the evaluation). One job at a time per engine runs the heavy work; the rest queue behind it, so two exports never fight for memory."""

from __future__ import annotations

import contextvars
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


class JobCancelled(Exception):
    """Raised at a checkpoint when the person (or agent) cancelled the running job."""


@dataclass
class Job:
    id: str
    tool: str
    args: dict
    state: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    stage: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    heartbeat: float = field(default_factory=time.time)
    finished: float | None = None
    result: Any = None
    error: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def view(self, with_result: bool = True) -> dict:
        now = time.time()
        out = {
            "job": self.id, "tool": self.tool, "state": self.state, "progress": round(self.progress, 3), "stage": self.stage,
            "running_seconds": round((self.finished or now) - self.started, 1) if self.started else 0.0,
            "seconds_since_heartbeat": round(now - self.heartbeat, 1),
        }
        if self.state == "failed":
            out["error"] = self.error
        if self.state == "done" and with_result:
            out["result"] = self.result
        return out


CURRENT: contextvars.ContextVar[Job | None] = contextvars.ContextVar("ridgelifter_job", default=None)


def hook() -> Callable[[str, float], None] | None:
    """A progress callback for the job running in this thread (reports progress, beats the heart, honours cancel), or None outside a job."""
    job = CURRENT.get()
    if job is None:
        return None

    def progress(stage: str, frac: float) -> None:
        job.stage, job.progress, job.heartbeat = str(stage), max(job.progress, min(float(frac), 0.99)), time.time()
        if job.cancel.is_set():
            raise JobCancelled()

    return progress


def checkpoint(stage: str | None = None) -> None:
    """Beat the heart and stop here if the job was cancelled (a no-op outside a job)."""
    job = CURRENT.get()
    if job is None:
        return
    job.heartbeat = time.time()
    if stage:
        job.stage = stage
    if job.cancel.is_set():
        raise JobCancelled()


class JobManager:
    def __init__(self, keep: int = 30) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()  # one heavy job at a time
        self.keep = keep

    def start(self, tool: str, args: dict, runner: Callable[[], Any]) -> Job:
        job = Job(uuid.uuid4().hex[:8], tool, dict(args))
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > self.keep:
                old = self._order.pop(0)
                if self._jobs.get(old) and self._jobs[old].state in ("done", "failed", "cancelled"):
                    self._jobs.pop(old, None)
                else:
                    self._order.append(old)
                    break

        def run() -> None:
            with self._run_lock:
                if job.cancel.is_set():
                    job.state, job.finished = "cancelled", time.time()
                    return
                job.state, job.started, job.heartbeat = "running", time.time(), time.time()
                tok = CURRENT.set(job)
                try:
                    job.result = runner()
                    job.progress, job.state = 1.0, "done"
                except JobCancelled:
                    job.state = "cancelled"
                except Exception as e:  # noqa: BLE001: reported through job_status
                    job.state, job.error = "failed", f"{type(e).__name__}: {e}"
                    job.trace = traceback.format_exc()  # type: ignore[attr-defined]
                finally:
                    CURRENT.reset(tok)
                    job.finished = time.time()

        threading.Thread(target=run, name=f"job-{job.id}", daemon=True).start()
        return job

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def list(self) -> list[Job]:
        with self._lock:
            return [self._jobs[i] for i in self._order if i in self._jobs]
