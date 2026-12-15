"""Receipts (the jsonl event stream), the artifact writer, the result.json writer and the per-phase budget clock.
Receipt event names are frozen; `Receipts` never raises (I/O errors -> stderr once).
"""
from __future__ import annotations

import collections
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from robots.libero.atomharness.schema import to_jsonable

if TYPE_CHECKING:
    from robots.libero.atomharness.robot import Robot

PHASES = ("scan", "plan", "fit", "start", "vla", "primitive", "chunks", "identity", "verify", "planner_query", "final_check")
# executor billing: start = Method.start (incl. its looks and travel), vla / primitive / chunks = Method.execute by method kind
# (chunks: the chunked methods),
# identity = postcheck of a GRASP, verify = postcheck of other steps + E1 + already-true checks. Perception keeps its own
# counters (`Perception.stats() -> dict`), reported as result["perception"].

EVENTS = ("scan", "plan", "plan_invalid", "fixture_fit", "step", "skip", "precondition", "method", "start", "vla", "prim",
          "observe", "identity", "verify", "recovery", "query", "final_check", "budget", "end", "error",
          "chunk")   # frozen; "chunk" = one chunk attempt of a chunked method
TAIL = 200                      # receipts kept in RAM (result.json reads the stream back from disk)
TRACE_LEVELS = ("min", "std", "full")
MIN_KEEP = ("planner",)         # at trace level `min` only the planner images (names under planner/) are kept


def _safe(v):
    """to_jsonable, or a short string for what it refuses (a receipt never raises; a bug stays visible)."""
    try:
        return to_jsonable(v)
    except ValueError as e:
        return f"<unserializable {type(v).__name__}: {e}>"[:200]


class Receipts:
    """Append-only receipt stream `<out>/receipts.jsonl`: one flushed JSON line per event (crash-safe), O(1) RAM except a
    200-line tail. Never raises."""

    def __init__(self, path: Path):
        """Open the jsonl stream at `path` for appending."""
        self.path = Path(path)
        self._tail: collections.deque[dict] = collections.deque(maxlen=TAIL)
        self._robot = None
        self._warned = False
        self.n = 0
        self._f = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "a", buffering=1)
        except OSError as e:
            self._warn(e)

    def _warn(self, e: Exception) -> None:
        if not self._warned:
            self._warned = True
            print(f"[receipts] {self.path}: {type(e).__name__}: {e}", file=sys.stderr)

    def add(self, event: str, **fields) -> None:
        """Append one line {t (unix), env_step (if a robot is bound), event, sid / atom when given, **fields}."""
        try:
            rec: dict = {"t": round(time.time(), 3)}
            if self._robot is not None:
                try:
                    rec["env_step"] = int(self._robot.env_steps)
                except Exception:  # noqa: BLE001
                    rec["env_step"] = None
            rec["event"] = event
            for k, v in fields.items():
                rec[k] = _safe(v)
            line = json.dumps(rec, default=str)
            self._tail.append(json.loads(line))
            self.n += 1
            if self._f is not None:
                self._f.write(line + "\n")
                self._f.flush()
        except Exception as e:  # noqa: BLE001
            self._warn(e)

    def tail(self, n: int = 40) -> list[dict]:
        """The last `n` receipt dicts as written (from the in-RAM tail)."""
        return list(self._tail)[-n:] if n > 0 else []

    def bind_robot(self, robot: Robot) -> None:
        """Bind the robot whose `env_steps` every later line carries as `env_step`."""
        self._robot = robot

    def close(self) -> None:
        try:
            if self._f is not None:
                self._f.close()
        except OSError as e:
            self._warn(e)
        self._f = None


class ArtifactWriter:
    """Writes episode artifacts under `out_dir` by trace level: `min` planner images only, `std` + scan / verification
    looks, `full` + float16 world maps. Each save returns the path, or None when the level does not keep it."""

    def __init__(self, out_dir: Path, trace_level: str):
        """Artifacts go under `out_dir`; `trace_level` in {"min", "std", "full"}."""
        if trace_level not in TRACE_LEVELS:
            raise ValueError(f"trace_level {trace_level!r} not in {TRACE_LEVELS}")
        self.out_dir = Path(out_dir)
        self.trace_level = trace_level
        self.n_saved = 0
        self.errors = 0

    def _path(self, name: str, suffix: str) -> Path:
        parts = [p for p in str(name).replace("\\", "/").split("/") if p not in ("", ".", "..")]
        p = self.out_dir.joinpath(*parts) if parts else self.out_dir / "artifact"
        if suffix and not p.name.endswith(suffix):
            p = p.with_name(p.name + suffix)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _keep(self, name: str) -> bool:
        return self.trace_level != "min" or str(name).startswith(MIN_KEEP)

    def _failed(self, name: str, e: Exception) -> None:   # an artifact never ends an episode
        self.errors += 1
        print(f"[artifacts] {name}: {type(e).__name__}: {e}", file=sys.stderr)

    def save_png(self, name: str, rgb: np.ndarray) -> str | None:
        """Save an RGB image as PNG; the path, or None if not kept at this trace level."""
        if not self._keep(name):
            return None
        try:
            from PIL import Image
            p = self._path(name, ".png")
            Image.fromarray(np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))).save(p)
            self.n_saved += 1
            return str(p)
        except Exception as e:  # noqa: BLE001
            self._failed(name, e)
            return None

    def save_npz16(self, name: str, arr: np.ndarray) -> str | None:
        """Save an array as float16 npz (world maps, `full` only); the path, or None."""
        if self.trace_level != "full":
            return None
        try:
            p = self._path(name, ".npz")
            np.savez_compressed(p, array=np.asarray(arr, dtype=np.float16))
            self.n_saved += 1
            return str(p)
        except Exception as e:  # noqa: BLE001
            self._failed(name, e)
            return None

    def save_bytes(self, name: str, data: bytes) -> str | None:
        """Save raw bytes (e.g. an encoded image); the path, or None."""
        if not self._keep(name):
            return None
        try:
            p = self._path(name, "")
            p.write_bytes(bytes(data))
            self.n_saved += 1
            return str(p)
        except Exception as e:  # noqa: BLE001
            self._failed(name, e)
            return None


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size <= 64 else f"<ndarray {o.shape}>"
    return str(o)


def _read_receipts(path: Path, max_bytes: int) -> tuple[list, int]:
    """The receipt lines of `path`, parsed. Above `max_bytes` the first lines and the last lines that fit half the budget
    each are kept (at least the first and the last line) and the middle is dropped; returns (lines, n_dropped)."""
    if not path.exists():
        return [], 0
    lines = [ln for ln in path.read_bytes().splitlines() if ln.strip()]
    dropped = 0
    if sum(len(ln) + 1 for ln in lines) > max_bytes:
        half = max_bytes // 2
        head, used = [], 0
        for ln in lines:
            if used + len(ln) + 1 > half:
                break
            head.append(ln)
            used += len(ln) + 1
        head = head or lines[:1]
        tail, used = [], 0
        for ln in reversed(lines[len(head):]):
            if used + len(ln) + 1 > half:
                break
            tail.append(ln)
            used += len(ln) + 1
        if not tail and len(lines) > len(head):
            tail = [lines[-1]]
        dropped = len(lines) - len(head) - len(tail)
        lines = head + tail[::-1]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:              # a line cut by a crash: kept as text
            out.append({"event": "unparsed", "text": ln.decode(errors="replace")[:500]})
    return out, dropped


def write_result(path: Path, result: dict, *, receipts_path: Path | None = None, max_receipt_bytes: int = 5_000_000) -> None:
    """Write result.json atomically (tmp + rename, default=str). With `receipts_path`, result["receipts"] = the lines of
    receipts.jsonl read back FROM DISK; above `max_receipt_bytes` the first and last lines are kept and
    result["receipts_truncated"] = n_dropped."""
    path = Path(path)
    if receipts_path is not None:
        recs, dropped = _read_receipts(Path(receipts_path), max_receipt_bytes)
        result["receipts"] = recs
        if dropped:
            result["receipts_truncated"] = dropped
        else:
            result.pop("receipts_truncated", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1, default=_default)
    os.replace(tmp, path)


class PhaseClock:
    """Per-phase budget accounting of the executor: env steps and wall time per phase of PHASES."""
    sid: int | None                 # sid of the step the executor is running (set around run_step, None outside a step);
                                    # carried by every `budget` receipt (the frozen phase(name) takes no sid)

    def __init__(self, robot: Robot, receipts: Receipts):
        """Steps are read from `robot`; phase receipts go to `receipts`."""
        self.robot = robot
        self.receipts = receipts
        self.sid = None
        self._tot: dict[str, dict] = {}

    @contextlib.contextmanager
    def _run(self, name: str):
        s0, t0 = int(self.robot.env_steps), time.time()
        try:
            yield
        finally:
            steps, wall = int(self.robot.env_steps) - s0, time.time() - t0
            tot = self._tot.setdefault(name, {"steps": 0, "wall_s": 0.0, "n": 0})
            tot["steps"] += steps
            tot["wall_s"] += wall
            tot["n"] += 1
            self.receipts.add("budget", what="phase", phase=name, steps=steps, wall_s=round(wall, 3), sid=self.sid)

    def phase(self, name: str) -> contextlib.AbstractContextManager:
        """Context manager for phase `name` (in PHASES); on exit logs receipt `budget` {what: "phase", phase, steps, wall_s,
        sid}."""
        if name not in PHASES:
            raise ValueError(f"unknown phase {name!r}")
        return self._run(name)

    def totals(self) -> dict[str, dict]:
        """{phase: {"steps": int, "wall_s": float, "n": int}} -> result["phase_budget"]."""
        return {k: {"steps": v["steps"], "wall_s": round(v["wall_s"], 3), "n": v["n"]} for k, v in self._tot.items()}
