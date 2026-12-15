#!/usr/bin/env python
"""The VLA-alone baseline on one LIBERO-PRO episode.

The published RLinf-Pi05-LIBERO-130-fullshot-SFT checkpoint (served by the same VLA server as every other configuration)
gets the full task instruction and drives the robot end to end: observe -> one inference (5 actions, the server's libero
preset action_chunk 5) -> execute all 5 (env.chunk_step) -> repeat, until LIBERO's success signal (env terminated) or the
step limit. No planner, no harness, no LLM, no perception.

The episode is built exactly as an AtomHarness episode is built, by the same code: runtime.spawn_sim_server (init state
index = seed % the task's number of init states, env.rng seeded with seed), --max-episode-steps 10000 as
scripts/run_episode.sh, LiberoEnvClient (reset on connect) + one more reset (as LiberoPrimitives.reset),
Pi05VLAClient(embodiment="libero"), predict(options={"mode": "eval"}) as Robot.vla_chunk. RLinf's reset runs 15 settle
steps with the gripper open (not counted, like openpi's num_steps_wait).

Step limit = openpi's standard LIBERO evaluation limit of the suite family (examples/libero/main.py: spatial 220, object
280, goal 300, libero_10 520); the PRO variants keep their family's limit. success_step = first env step at which LIBERO
reported success.
result.json: terminated = success within the limit (run_sweep.sh logs this field), success_step, env_steps, n_infer,
wall_s, llm_calls 0, task_language.
An exception writes result_error.json and exits 3 WITHOUT result.json (run_sweep.sh retries once; infrastructure failure).

  python baselines/vla_alone.py --suite libero_goal_swap --task 3 --seed 9 --out <dir>
     [--vla-endpoint http://127.0.0.1:8223] [--cuda-device 0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = str(Path(__file__).resolve().parents[1])   # the repository root
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

STD_LIMIT = {"spatial": 220, "object": 280, "goal": 300, "10": 520}   # openpi examples/libero/main.py max_steps


def family(suite: str) -> str:
    s = suite.replace("libero_", "")
    for f in ("spatial", "object", "goal", "10"):
        if s == f or s.startswith(f + "_"):
            return f
    raise ValueError(f"unknown suite family: {suite}")


def run(a) -> dict:
    from robots.libero.env_client import LiberoEnvClient
    from robots.libero.atomharness import runtime
    from robots.libero.atomharness.video import EpisodeVideo
    from rpent.robots.components.pi05_vla_client import Pi05VLAClient
    from rpent.utils.rpc import make_rpc_client, wait_for_ready

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fam = family(a.suite)
    limit = STD_LIMIT[fam]
    ns = argparse.Namespace(suite=a.suite, task=a.task, seed=a.seed, max_episode_steps=10000, cuda_device=a.cuda_device)
    t0 = time.time()
    daemon, ep = runtime.spawn_sim_server(ns, out)
    video = None
    try:
        wait_for_ready(make_rpc_client(ep), daemon=daemon, timeout_s=300.0)
        env = LiberoEnvClient(make_rpc_client(ep), expected_meta={"suite": a.suite, "task": a.task, "seed": a.seed,
                                                                   "max_episode_steps": 10000})   # resets on connect
        vla = Pi05VLAClient(make_rpc_client(a.vla_endpoint), embodiment="libero")
        obs, _ = env.reset()                                    # the second reset, as LiberoPrimitives.reset in a cell
        lang = env.get_task_language() or ""
        video = EpisodeVideo(out / "episode.mp4", mode="light")
        video.on_step("chunk", obs)
        t_loop = time.time()
        steps = n_infer = 0
        success_step = None
        while steps < limit and not env.terminated:
            o = dict(obs)
            o["task_descriptions"] = lang
            o.setdefault("extra_view_images", None)
            acts = np.asarray(vla.predict(o, options={"mode": "eval"}))
            n_infer += 1
            if acts.ndim != 2 or acts.shape[1] != 7 or len(acts) == 0:
                raise RuntimeError(f"vla chunk shape {acts.shape}")
            obs, _rew, term, _trunc, _info = env.chunk_step(acts)
            term = np.asarray(term).reshape(-1)
            if term.any() and success_step is None:
                success_step = steps + int(np.argmax(term)) + 1
            steps += len(acts)
            video.on_step("chunk", obs)
        vid = video.close()
        video = None
        return {
            "terminated": bool(success_step is not None and success_step <= limit),
            "success": bool(success_step is not None and success_step <= limit), "success_step": success_step,
            "env_terminated": bool(env.terminated), "limit": limit, "family": fam, "env_steps": steps,
            "n_infer": n_infer, "wall_s": round(time.time() - t_loop, 1),
            "total_wall_s": round(time.time() - t0, 1), "llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
            "suite": a.suite, "task": a.task, "seed": a.seed, "task_language": lang,
            "vla_endpoint": a.vla_endpoint, "video": vid, "error": None,
        }
    finally:
        if video is not None:
            try:
                video.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            daemon.stop()
        except Exception as e:  # noqa: BLE001
            print(f"[vla_alone] stopping env server: {type(e).__name__}: {e}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vla-endpoint", default=os.environ.get("VLA_EP", "http://127.0.0.1:8223"))
    ap.add_argument("--cuda-device", type=int, default=int(os.environ.get("CUDA_DEV", "0")))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        res = run(a)
    except Exception as e:  # noqa: BLE001  (infrastructure: no result.json, the runner retries once)
        (out / "result_error.json").write_text(json.dumps({"error": f"{type(e).__name__}: {e}"[:500],
                                                           "traceback": traceback.format_exc()[-4000:]}, indent=1))
        print(f"[vla_alone] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 3
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, default=str))
    tmp.replace(out / "result.json")
    print(json.dumps({k: res.get(k) for k in ("terminated", "success_step", "env_steps", "n_infer", "wall_s")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
