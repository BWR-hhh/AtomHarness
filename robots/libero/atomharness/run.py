#!/usr/bin/env python
"""Run one LIBERO-PRO episode with AtomHarness.

  python -m robots.libero.atomharness.run --suite libero_goal_swap --task 3 --seed 7 --vla-endpoint http://127.0.0.1:8223 \
      --sam3-endpoint http://127.0.0.1:8114 --cuda-device 0 --output-dir runs/x --agent-takeover
--agent-takeover turns the LLM agent on (the full system). --no-vla-chunks: every chunk of the chunked methods runs its
harness micro fallback (the VLA service is never asked).
Writes <output-dir>/result.json, prefix.txt and python.log and prints a summary line; exit code 0 iff terminated (or a
--stop-after check run).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):                       # `python robots/libero/atomharness/run.py` (the -m form needs nothing)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from robots.libero import robot_spec  # noqa: E402
from robots.libero.atomharness import executor, log, runtime  # noqa: E402

SUMMARY_KEYS = ("terminated", "wall_s", "llm_calls", "input_tokens", "cached_tokens", "output_tokens", "error")   # line
PYTHON_LOG = "python.log"       # the cell's python logging (fixtures' stove dark-pixel count [cal])
_PKG_LOGGER = executor.__name__.rpartition(".")[0]     # "robots.libero.atomharness", also under `python robots/libero/atomharness/run.py`


def _parser() -> argparse.ArgumentParser:
    """The flags of robot_spec._add_cli_args plus the episode flags."""
    ap = argparse.ArgumentParser(description="One LIBERO-PRO episode with AtomHarness")
    robot_spec._add_cli_args(ap)     # --suite --task --seed --env/vla/sam3-endpoint --cuda-device --max-episode-steps
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--model", default="gpt-6-astra")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-completion-tokens", type=int, default=4000)
    ap.add_argument("--llm-base-url-env", default=None, help="env var holding the planner base URL (default OPENAI_BASE_URL)")
    ap.add_argument("--llm-api-key-env", default=None, help="env var holding the planner API key (default OPENAI_API_KEY)")
    ap.add_argument("--max-llm-calls", type=int, default=8)
    ap.add_argument("--max-queries", type=int, default=4)
    ap.add_argument("--time-budget-s", type=float, default=runtime.config.TIME_BUDGET_S)
    ap.add_argument("--env-step-cap", type=int, default=9000)
    ap.add_argument("--video", choices=["off", "light", "full"], default="light")
    ap.add_argument("--trace-level", choices=["min", "std", "full"], default="std")
    ap.add_argument("--disable-methods", default=None,
                    help="comma list of method ids (schema.METHOD_IDS); a '*' item is a pattern over them")
    ap.add_argument("--no-vla-chunks", action="store_true", default=False,
                    help="every chunk runs its harness micro fallback (the no-VLA configuration)")
    ap.add_argument("--agent-takeover", action="store_true", default=False,
                    help="an LLM agent takes over a goal atom whose step ran out of methods (agent.py)")
    ap.add_argument("--stop-after", choices=["scan", "plan", "fit"], default=None)
    return ap


def _python_log(out: Path):
    """Configure python logging for the cell (nothing else does): `<out>/python.log` gets this package's INFO and above
    (`robots.libero.atomharness.*`: fixtures' stove dark-pixel count [cal], fixtures' no-mask fallback, Robot / EpisodeVideo warnings)
    and every other logger's WARNING and above (no third-party INFO); stderr keeps WARNING and above, as logging's last resort
    printed them before; stdout gets nothing (it carries the summary line). Set up once Runtime is built (the out dir is
    known): a warning of the build itself (Robot's rot check, receipted by the executor too) still reaches stderr only.
    Returns an undo callable (handlers removed and closed, the package logger's level restored) for an in-process caller."""
    root, pkg = logging.getLogger(), logging.getLogger(_PKG_LOGGER)
    fh = logging.FileHandler(out / PYTHON_LOG, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.addFilter(lambda r: r.levelno >= logging.WARNING or r.name == _PKG_LOGGER or r.name.startswith(_PKG_LOGGER + "."))
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    eh = logging.StreamHandler(sys.stderr)
    eh.setLevel(logging.WARNING)
    eh.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    level = pkg.level
    pkg.setLevel(logging.INFO)                       # the root stays at WARNING: the package's INFO records are made, others' are not
    root.addHandler(fh)
    root.addHandler(eh)

    def undo() -> None:
        for h in (fh, eh):
            root.removeHandler(h)
            h.close()
        pkg.setLevel(level)
    return undo


def _terminated(rt) -> bool:
    try:
        return bool(rt.robot.terminated)
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    """Parse the flags, build Runtime (a failure there propagates: no result.json), route python logging to python.log,
    run one Episode, write result.json + prefix.txt, print the summary line; returns 0 iff terminated or
    --stop-after."""
    t_start = time.time()
    ap = _parser()
    args = ap.parse_args()
    try:
        executor._disabled(args.disable_methods)
    except ValueError as e:
        ap.error(str(e))
    args.t_start = t_start                          # total_wall_s base (seconds since run.py start)
    rt = runtime.Runtime(args)                    # any failure here: no result.json, the runner retries
    out = Path(rt.output_dir)
    unlog = _python_log(out)
    try:
        ep = None
        try:
            ep = executor.Episode(rt, args)
            (out / "prefix.txt").write_text(ep.prefix)
            result = ep.run()                       # never raises; writes result.json itself
        except Exception as e:  # noqa: BLE001  (Episode construction failed: still a result.json with the error)
            result = {"terminated": _terminated(rt), "success": _terminated(rt), "error": f"{type(e).__name__}: {e}",
                      "traceback": traceback.format_exc()[-3000:], "timeout": False}
            if ep is not None:
                result.update(wall_s=round(time.time() - ep.t0, 1), **ep.llm.stats())
            try:
                result["video"] = rt.video.close()
            except Exception:  # noqa: BLE001
                pass
        finally:
            rt.close()
        result.update(suite=args.suite, task=args.task, seed=args.seed,
                      vla_chunks=not args.no_vla_chunks, vla_endpoint=args.vla_endpoint, sam3_endpoint=args.sam3_endpoint,
                      total_wall_s=round(time.time() - t_start, 1))
        result.setdefault("task_language", getattr(rt, "task_language", None))
        log.write_result(out / "result.json", result, receipts_path=out / "receipts.jsonl")
        print(json.dumps({k: result.get(k) for k in SUMMARY_KEYS}))
        return 0 if result.get("terminated") or result.get("stopped_after") else 1
    finally:
        unlog()


if __name__ == "__main__":
    raise SystemExit(main())
