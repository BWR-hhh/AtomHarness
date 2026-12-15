"""Build the services of one episode: spawn the simulator server and wait for it, connect to / spawn the VLA and
SAM 3 servers, and build Robot, Perception, Receipts, ArtifactWriter and EpisodeVideo.

Any exception here propagates, so run.py writes NO result.json and the runner retries the episode.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from robots.libero import robot_spec
from robots.libero.tools import LiberoPrimitives
from robots.libero.atomharness import config, log, perception, robot as robot_mod  # noqa: F401
from robots.libero.atomharness import video as video_mod
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import make_rpc_client, wait_for_ready

if TYPE_CHECKING:
    from robots.libero.atomharness.log import ArtifactWriter, Receipts
    from robots.libero.atomharness.perception import Perception
    from robots.libero.atomharness.robot import Robot
    from robots.libero.atomharness.video import EpisodeVideo
    from rpent.robots.components.sam3_client import Sam3Client

SIM_SERVER = Path(__file__).resolve().parent / "sim_server.py"
ENV_READY_S = 300.0             # wait_for_ready timeout of the spawned simulator server (as _init_runtime's 300 s)


class Runtime:
    """The services of one episode: (1) robot_spec._output_dir, (2) the simulator server spawned + wait_for_ready
    (unless --env-endpoint), (3) robot_spec._init_runtime for VLA / SAM 3, (4) LiberoPrimitives.reset() -> Robot and the
    other services."""
    args: argparse.Namespace
    output_dir: Path
    daemons: list                   # owned VLA / SAM 3 daemons + the env server LAST (stopped in this order)
    robot: Robot
    perc: Perception
    receipts: Receipts
    art: ArtifactWriter
    video: EpisodeVideo
    task_language: str
    sam3: Sam3Client
    env_endpoint: str

    def __init__(self, args: argparse.Namespace):
        """Build every service of the cell from the run.py flags; on an _init_runtime failure stop the spawned env server
        and re-raise."""
        self.args = args
        self.daemons = []
        out = self.output_dir = robot_spec._output_dir(args)
        out.mkdir(parents=True, exist_ok=True)
        daemon = None
        if args.env_endpoint is None:                       # (2): the simulator server, so _init_runtime only connects
            daemon, ep = spawn_sim_server(args, out)
            try:
                wait_for_ready(make_rpc_client(ep), daemon=daemon, timeout_s=ENV_READY_S)   # fails fast if it dies
            except BaseException:
                daemon.stop()
                raise
            args.env_endpoint = ep
        self.env_endpoint = args.env_endpoint
        try:
            owned, kwargs = robot_spec._init_runtime(args, out)   # (3) env by endpoint, VLA / SAM 3
        except BaseException:
            if daemon is not None:
                daemon.stop()
            raise
        self.daemons = list(owned) + ([daemon] if daemon is not None else [])
        try:
            self._build(args, out, kwargs)                  # (4)
        except BaseException:
            self.close()
            raise

    def _build(self, args: argparse.Namespace, out: Path, kwargs: dict) -> None:
        prims = LiberoPrimitives(env=kwargs["env"], model=kwargs["model"], sam3_client=kwargs["sam3_client"],
                                 check_cancelled=lambda: None)
        prims.reset()
        self.sam3 = kwargs["sam3_client"]
        trace_level = getattr(args, "trace_level", "std")
        self.video = video_mod.EpisodeVideo(out / "episode.mp4", mode=getattr(args, "video", "light"))
        self.robot = robot_mod.Robot(prims, step_cap=int(getattr(args, "env_step_cap", config.BUDGETS.env_steps)),
                                     video=self.video)
        self.receipts = log.Receipts(out / "receipts.jsonl")
        self.receipts.bind_robot(self.robot)
        self.art = log.ArtifactWriter(out, trace_level)
        self.perc = perception.Perception(self.robot, self.sam3, self.art, trace_level=trace_level)
        self.task_language = kwargs["env"].get_task_language() or ""

    def close(self) -> None:
        """Stop the daemons in order (the env server last), ignoring their errors."""
        rec = getattr(self, "receipts", None)
        if rec is not None:
            rec.close()
        for d in self.daemons:
            try:
                d.stop()
            except Exception as e:  # noqa: BLE001
                print(f"[runtime] stopping {getattr(d, 'name', d)}: {type(e).__name__}: {e}", file=sys.stderr)


def spawn_sim_server(args, output_dir: Path) -> tuple[ProcessDaemon, str]:
    """Start sim_server.py for the episode (the flags of robots/libero/env_server.py incl. --parent-watch,
    log_path=output_dir/"env_server.log"); returns (daemon, endpoint) where endpoint is the string
    f"http://{host}:{port}", not an RpcClient (the caller builds make_rpc_client(ep) for wait_for_ready). Called only
    when args.env_endpoint is None (Runtime step 2)."""
    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="env_server",
        cmd=[sys.executable, str(SIM_SERVER), "--suite", args.suite, "--task", str(args.task), "--seed", str(args.seed),
             "--max-episode-steps", str(args.max_episode_steps), "--transport", "http", "--host", host, "--port", str(port),
             "--parent-watch", *robot_spec._cuda_args(args)],
        env_overrides={"LIBERO_TYPE": "pro", "MUJOCO_GL": "egl", "ROBOT_PLATFORM": "LIBERO"},
        log_path=str(Path(output_dir) / "env_server.log"),
    )
    daemon.start()
    return daemon, f"http://{host}:{port}"
