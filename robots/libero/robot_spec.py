# This file was modified from the RPent original (see NOTICE).
# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LIBERO runtime hooks: the shared command-line flags of an episode and the start of its services."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.utils.config import get_repo_root
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import make_rpc_client, wait_for_ready
from rpent.utils.rpc.http_rpc import HttpRpcClient

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient


def _add_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register the LIBERO flags on ``parser``."""
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument(
        "--suite",
        default=None,
        required=True,
        help="e.g. libero_object_task, libero_spatial_swap",
    )
    parser.add_argument("--task", type=int, default=None, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--env-endpoint",
        default=None,
        help="[protocol://]host:port of an existing env_server "
        "(protocol=http|socket, defaults to http). "
        "If unset, a local env_server is spawned.",
    )
    parser.add_argument(
        "--vla-endpoint",
        default=None,
        help="[protocol://]host:port of an existing vla_server "
        "(protocol=http|socket, defaults to http). "
        "If unset, a local vla_server is spawned.",
    )
    parser.add_argument(
        "--sam3-endpoint",
        default=None,
        help="[protocol://]host:port of an existing SAM3 server "
        "(protocol=http|socket, defaults to http). "
        "If unset, a local SAM3 server is spawned.",
    )
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="GPU device to expose via CUDA_VISIBLE_DEVICES.",
    )


def _output_dir(args: argparse.Namespace) -> Path:
    """The output directory of the run: ``--output-dir``, else ``logs/<timestamp>_<suite>_t<task>_s<seed>``."""
    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = (
            get_repo_root()
            / "logs"
            / f"{timestamp}_{args.suite}_t{args.task}_s{args.seed}"
        )
    return Path(output_dir)


def _cuda_args(args: argparse.Namespace) -> list[str]:
    return (
        ["--cuda-device", str(args.cuda_device)] if args.cuda_device is not None else []
    )


def _spawn_vla_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    if args.vla_endpoint is not None:
        return None, make_rpc_client(args.vla_endpoint)

    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="vla_server",
        cmd=[
            sys.executable,
            str(
                get_repo_root()
                / "rpent"
                / "robots"
                / "components"
                / "pi05_vla_server.py"
            ),
            "--embodiment",
            "libero",
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            *_cuda_args(args),
        ],
        log_path=str(output_dir / "vla_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _spawn_sam3_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    if args.sam3_endpoint is not None:
        return None, make_rpc_client(args.sam3_endpoint)

    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="sam3_server",
        cmd=[
            sys.executable,
            str(get_repo_root() / "rpent" / "robots" / "components" / "sam3_server.py"),
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            *_cuda_args(args),
        ],
        log_path=str(output_dir / "sam3_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _stop_owned_daemons(daemons: dict[str, ProcessDaemon]) -> None:
    """Stop owned daemons in reverse insertion order."""
    for daemon in reversed(list(daemons.values())):
        try:
            daemon.stop()
        except Exception:
            pass


def _try_spawn_server(
    daemons: dict[str, ProcessDaemon],
    component: str,
    spawn_fn: Callable[[], tuple[ProcessDaemon | None, RpcClient]],
) -> tuple[ProcessDaemon | None, RpcClient]:
    try:
        daemon, rpc = spawn_fn()
        if daemon is not None:
            daemons[component] = daemon
        return daemon, rpc
    except Exception as exc:
        _stop_owned_daemons(daemons)
        raise RuntimeError(f"[{component}] spawn failed: {exc}") from exc


def _try_wait_server(
    daemons: dict[str, ProcessDaemon],
    component: str,
    rpc: RpcClient,
    daemon: ProcessDaemon | None,
    timeout_s: float,
    *,
    post_fn: Callable[[], Any] | None = None,
):
    try:
        wait_for_ready(rpc, daemon=daemon, timeout_s=timeout_s)
        result = None
        if post_fn is not None:
            result = post_fn()
    except Exception as exc:
        _stop_owned_daemons(daemons)
        raise RuntimeError(
            f"[{component}] wait / client connect failed: {exc}"
        ) from exc
    return result


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Connect to the env server at ``args.env_endpoint`` and start (or connect to) the VLA and SAM 3 servers."""
    from robots.libero.env_client import LiberoEnvClient
    from rpent.robots.components.pi05_vla_client import Pi05VLAClient
    from rpent.robots.components.sam3_client import Sam3Client

    starters = {
        "env": lambda: (None, make_rpc_client(args.env_endpoint)),
        "vla": lambda: _spawn_vla_server(args, output_dir),
        "sam3": lambda: _spawn_sam3_server(args, output_dir),
    }
    connectors = {
        "env": lambda rpc: {
            "env": LiberoEnvClient(
                rpc,
                expected_meta={
                    "suite": args.suite,
                    "task": args.task,
                    "seed": args.seed,
                    "max_episode_steps": args.max_episode_steps,
                },
            )
        },
        "vla": lambda rpc: {"model": Pi05VLAClient(rpc, embodiment="libero")},
        "sam3": lambda rpc: {"sam3_client": Sam3Client(rpc)},
    }

    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    owned_daemons: dict[str, ProcessDaemon] = {}
    for component, starter in starters.items():
        pending[component] = _try_spawn_server(owned_daemons, component, starter)

    primitives_kwargs: dict[str, Any] = {}
    for component in ("env", "sam3", "vla"):
        daemon, rpc = pending[component]
        component_kwargs = _try_wait_server(
            owned_daemons,
            component,
            rpc,
            daemon,
            300.0,
            post_fn=partial(connectors[component], rpc),
        )
        primitives_kwargs.update(component_kwargs)

    return list(owned_daemons.values()), primitives_kwargs
