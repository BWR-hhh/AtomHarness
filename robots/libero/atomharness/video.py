"""Streaming episode video: frames are written as they arrive, nothing is buffered (O(1) RAM).
"""
from __future__ import annotations

import logging
from pathlib import Path

import imageio
import numpy as np

MODES = ("off", "light", "full")

logger = logging.getLogger(__name__)


class EpisodeVideo:
    """mode "light" (default): the un-mirrored policy image every `every` scripted steps and the last frame of every VLA chunk;
    "full": every env step (Robot then asks chunk_step for all frames); "off": no file. Frames beyond max_frames are dropped
    (counted). A writer failure never reaches the robot: the video stops and close() reports it."""

    def __init__(self, path: Path, *, mode: str = "light", fps: int = 10, every: int = 2, size: int = 256,
                 max_frames: int = 6000):
        if mode not in MODES:
            raise ValueError(f"EpisodeVideo: mode {mode!r} not in {MODES}")
        self.path, self.mode = Path(path), mode
        self.fps, self.every, self.size, self.max_frames = int(fps), max(1, int(every)), int(size), int(max_frames)
        self.frames = self.dropped = self._scripted = 0
        self.error: str | None = None
        self._writer = None
        self._closed = False

    def on_step(self, kind: str, obs: dict) -> None:
        """Robot step hook (kind "step" | "chunk"): writes obs["main_images"][:, ::-1] when this step is sampled."""
        if self.mode == "off" or self._closed or self.error is not None:
            return
        if self.mode == "light" and kind == "step":
            self._scripted += 1
            if self._scripted % self.every:
                return
        if self.frames >= self.max_frames:
            self.dropped += 1
            return
        try:
            self._write(np.asarray(obs["main_images"])[:, ::-1])   # policy image -> natural view
        except Exception as e:  # noqa: BLE001  (the video is an artifact: it must never end the episode)
            self.error = f"{type(e).__name__}: {e}"
            logger.warning("EpisodeVideo: writing %s failed, video stopped: %s", self.path, self.error)
            self._close_writer()

    def _write(self, img: np.ndarray) -> None:
        if img.shape[0] != self.size or img.shape[1] != self.size:   # nearest-neighbour resize, no extra dependency
            r = (np.arange(self.size) * img.shape[0] // self.size)
            c = (np.arange(self.size) * img.shape[1] // self.size)
            img = img[r][:, c]
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = imageio.get_writer(str(self.path), fps=self.fps, codec="libx264", quality=6, macro_block_size=1)
        self._writer.append_data(np.ascontiguousarray(img, dtype=np.uint8))
        self.frames += 1

    def _close_writer(self) -> None:
        w, self._writer = self._writer, None
        if w is not None:
            try:
                w.close()
            except Exception as e:  # noqa: BLE001
                self.error = self.error or f"{type(e).__name__}: {e}"

    def close(self) -> dict:
        """Finish the file; returns {"path", "frames", "mode"} (plus "dropped", and "error" after a writer failure); path None
        when no file was written."""
        self._closed = True
        self._close_writer()
        out = {"path": str(self.path) if self.frames and self.path.is_file() else None, "frames": self.frames,
               "mode": self.mode, "dropped": self.dropped}
        if self.error is not None:
            out["error"] = self.error
        return out
