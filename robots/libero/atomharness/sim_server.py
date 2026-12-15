"""The simulator server of an episode: `robots/libero/env_server.py` served from a script that puts the repository root
first on sys.path.

Run as a script by `runtime.spawn_sim_server`. The first lines replace the script directory on sys.path by the repository
root (no module of this package can shadow a top-level module; the spawned env worker inherits sys.path) and import
`robots.libero.env_server` before anything that imports MuJoCo (it asserts MuJoCo is not yet imported and sets
MUJOCO_GL=egl).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[3])   # the repository root

from robots.libero.env_server import LiberoEnvFacade, make_env  # noqa: E402

from rpent.utils.logging import get_logger  # noqa: E402

logger = get_logger("env_server")


def main():
    """The CLI of env_server.main, serving the same LiberoEnvFacade; only the GPU setup differs (below)."""
    p = argparse.ArgumentParser()
    p.add_argument("--transport", choices=["socket", "http"], default="http")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--suite", type=str, default="libero_spatial")
    p.add_argument("--task", type=int, default=9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-episode-steps", type=int, default=10000)
    p.add_argument("--parent-watch", action="store_true", help="watch parent process via stdin pipe and exit when it dies")
    p.add_argument("--cuda-device", type=int, default=None,
                   help="GPU device to pin MuJoCo EGL rendering and the torch default device to (physical CUDA ordinal).")
    args = p.parse_args()
    print(f"[sim_server] suite={args.suite} task={args.task} seed={args.seed}", file=sys.stderr, flush=True)

    if args.cuda_device is not None:
        # as env_server.main: never set CUDA_VISIBLE_DEVICES (robosuite's import-time assertion breaks the EGL <-> CUDA
        # mapping on multi-GPU hosts); pin MuJoCo by MUJOCO_EGL_DEVICE_ID and torch by torch.cuda.set_device
        prev = os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        if prev is not None:
            logger.warning("CUDA_VISIBLE_DEVICES=%s is set; clearing it and pinning via MUJOCO_EGL_DEVICE_ID + "
                           "torch.cuda.set_device(--cuda-device=%s) instead", prev, args.cuda_device)
        from rpent.utils.egl import configure_egl_device

        configure_egl_device(args.cuda_device)
        # torch counts GPUs by NVML and then checks every one at CUDA init: a GPU in a "requires reset" state
        # kills that check. Expose only the pinned GPU while torch initialises, then clear the variable again before
        # robosuite is imported (its import-time assertion reads it), as above.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
        import torch

        torch.cuda.set_device(0)
        torch.cuda.init()
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    raw_env = make_env(args.task, args.seed, suite_name=args.suite, max_episode_steps=args.max_episode_steps)
    facade = LiberoEnvFacade(raw_env, meta={"suite": args.suite, "task": args.task, "seed": args.seed,
                                            "max_episode_steps": args.max_episode_steps})
    try:
        facade.serve(transport=args.transport, host=args.host, port=args.port, parent_watch=args.parent_watch)
    finally:
        facade.close()


if __name__ == "__main__":
    main()
