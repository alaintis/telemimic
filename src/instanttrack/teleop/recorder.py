"""Flight recorder for a G1 teleop run: operator input, policy input/output and robot state.

The control and PICO threads only copy values into memory. One low-priority thread writes
finished chunks to disk, so a slow disk loses recorded data and never delays the robot.
Chunks are complete files, so a crash loses at most the last five seconds.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import time
from pathlib import Path

import numpy as np

PHASES = {"damping": 0, "moving": 1, "holding": 2, "policy": 3}
LINKS = {"off": 0, "follow": 1, "hold": 2, "lost": 3, "paused": 3}

TICK_FIELDS = {
    "t": ("f8", ()), "phase": ("u1", ()), "link": ("u1", ()), "weight": ("f4", ()), "buttons": ("u1", ()),
    "yaw": ("f8", ()), "q": ("f4", (29,)), "dq": ("f4", (29,)), "gyro": ("f4", (3,)), "rotation": ("f4", (9,)),
    "target": ("f4", (29,)), "obs": ("f4", (99,)), "goal": ("f4", (390,)), "root": ("f4", (9,)),
    "action": ("f4", (29,)), "kp": ("f4", (29,)), "kd": ("f4", (29,)),
    "hand_input": ("f4", (2,)), "hand_target": ("f4", (14,)),
}
FRAME_FIELDS = {"rx": ("f8", ()), "stamp": ("i8", ()), "body": ("f4", (24, 7))}


class _Channel:
    """Single-producer chunk; a full chunk is handed to the writer without waiting."""

    def __init__(self, name, fields, size, recorder):
        self.name, self.fields, self.size, self.recorder = name, fields, size, recorder
        self.seq = 0
        self._new()

    def _new(self):
        self.n = 0
        self.data = {k: np.empty((self.size, *shape), kind) for k, (kind, shape) in self.fields.items()}

    def add(self, values):
        i = self.n
        for key, column in self.data.items():
            value = values.get(key)
            column[i] = (np.nan if column.dtype.kind == "f" else 0) if value is None else value
        self.n += 1
        if self.n == self.size:
            self.flush()

    def flush(self):
        if self.n:
            chunk = {k: v[: self.n] for k, v in self.data.items()}
            self.recorder._put(("chunk", f"{self.name}-{self.seq:06d}.npz", chunk, self.n, self.name))
            self.seq += 1
            self._new()


class RunRecorder:
    def __init__(self, directory, meta, tick_chunk=250, frame_chunk=360, max_bytes=1_000_000_000, queue_size=16,
                 tick_spec=None, frame_spec=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True)
        if tick_spec is not None or frame_spec is not None:
            meta = {**meta, "fields": {"ticks": _spec(tick_spec), "frames": _spec(frame_spec)}}
        (self.directory / "meta.json").write_text(json.dumps(meta, indent=1))
        self.max_bytes = max_bytes
        self.bytes = 0
        self.saved = {"ticks": 0, "frames": 0}
        self.dropped = {"ticks": 0, "frames": 0, "events": 0}
        self.error = None
        self.closed = False
        self._queue = queue.Queue(queue_size)
        self._ticks = _Channel("ticks", tick_spec or tick_fields(meta), tick_chunk, self)
        self._frames = _Channel("frames", frame_spec or FRAME_FIELDS, frame_chunk, self)
        self._writer = threading.Thread(target=self._write_loop, name="run-log", daemon=True)
        self._writer.start()

    @classmethod
    def create(cls, root, label, meta, min_free_bytes=2_000_000_000, **kwargs):
        """A recorder in a new run folder, or None: recording must never stop a trial."""
        try:
            root = Path(root)
            root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(root).free < min_free_bytes:
                print("Run recording off: less than 2 GB free.", flush=True)
                return None
            name = time.strftime("%Y%m%d-%H%M%S") + (f"-{label}" if label else "")
            recorder = cls(root / name, meta, **kwargs)
            print(f"Recording run to {recorder.directory}", flush=True)
            return recorder
        except Exception as exc:
            print(f"Run recording off: {exc}", flush=True)
            return None

    def tick(self, **values):
        try:
            self._ticks.add(values)
        except Exception as exc:
            self.error = self.error or repr(exc)

    def frame(self, rx=None, stamp=None, body=None, **values):
        try:
            self._frames.add({"rx": rx, "stamp": stamp, "body": body, **values})
        except Exception as exc:
            self.error = self.error or repr(exc)

    def event(self, t, text):
        self._put(("event", {"t": t, "text": text}))

    def _put(self, item):
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            kind = item[4] if item[0] == "chunk" else "events"
            self.dropped[kind] += item[3] if item[0] == "chunk" else 1

    def _write_loop(self):
        try:
            os.nice(10)  # On Linux this lowers only the calling thread.
        except OSError:
            pass
        events = None
        while True:
            item = self._queue.get()
            if item is None:
                break
            try:
                if item[0] == "event":
                    events = events or (self.directory / "events.jsonl").open("a")
                    events.write(json.dumps(item[1]) + "\n")
                    events.flush()
                elif self.bytes >= self.max_bytes:
                    self.dropped[item[4]] += item[3]
                else:
                    _, name, chunk, count, kind = item
                    temporary = self.directory / (name + ".partial")
                    with temporary.open("wb") as file:
                        np.savez_compressed(file, **chunk)
                    self.bytes += temporary.stat().st_size
                    temporary.replace(self.directory / name)
                    self.saved[kind] += count
            except Exception as exc:
                self.error = self.error or repr(exc)
                if item[0] == "chunk":
                    self.dropped[item[4]] += item[3]
        if events:
            events.close()

    def close(self, timeout=10.0):
        """Call after the control and PICO threads have stopped."""
        if self.closed:
            return
        self.closed = True
        self._ticks.flush()
        self._frames.flush()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                self._queue.put(None, timeout=max(0.01, deadline - time.monotonic()))
                break
            except queue.Full:
                continue
        self._writer.join(max(0.0, deadline - time.monotonic()))
        finished = not self._writer.is_alive()
        summary = {"saved": self.saved, "dropped": self.dropped, "bytes": self.bytes, "error": self.error,
                   "finished": finished}
        (self.directory / "summary.json").write_text(json.dumps(summary, indent=1))
        lost = sum(self.dropped.values())
        print(f"Run saved to {self.directory} ({self.bytes / 1e6:.1f} MB"
              + (f", {lost} samples lost" if lost else "") + (", writer did not finish" if not finished else "")
              + ")", flush=True)


def _join(directory, name, fields):
    parts = []
    for path in sorted(Path(directory).glob(f"{name}-*.npz")):
        with np.load(path) as chunk:
            first_key = next(iter(chunk.files))
            n = len(chunk[first_key])
            row = {}
            for k, (kind, shape) in fields.items():
                if k in chunk:
                    row[k] = chunk[k]
                else:
                    fill = np.nan if np.dtype(kind).kind == "f" else 0
                    row[k] = np.full((n, *shape), fill, kind)
            parts.append(row)
    if not parts:
        return {k: np.empty((0, *shape), kind) for k, (kind, shape) in fields.items()}
    return {k: np.concatenate([p[k] for p in parts]) for k in fields}


def _spec(fields):
    return None if fields is None else {k: [kind, list(shape)] for k, (kind, shape) in fields.items()}


def _fields(meta, name, default):
    spec = meta.get("fields", {}).get(name)
    return default if spec is None else {k: (kind, tuple(shape)) for k, (kind, shape) in spec.items()}


def tick_fields(meta):
    if "fields" in meta:
        return _fields(meta, "ticks", TICK_FIELDS)
    return TICK_FIELDS


def load_run(directory):
    """Returns (meta, ticks, frames, events)."""
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    events_path = directory / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()] if events_path.exists() else []
    frames = _fields(meta, "frames", FRAME_FIELDS)
    return meta, _join(directory, "ticks", tick_fields(meta)), _join(directory, "frames", frames), events
