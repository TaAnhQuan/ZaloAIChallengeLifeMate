"""Deadline-bounded JSON RPC to isolated model processes (Linux/WSL).

At most one request is outstanding. A late response is quarantined and discarded
before another request can be sent; it can never become the next sample's action.
ToolEnv stays in the caller. Worker cleanup happens outside sample timing.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import select
import struct
import subprocess
import time


MAX_FRAME = 8 * 1024 * 1024


class PipeChannel:
    """Two inherited OS pipes; no networking or socket permissions required."""
    def __init__(self, read_fd, write_fd):
        self.read_fd, self.write_fd = read_fd, write_fd
        self.timeout = None

    def settimeout(self, timeout):
        self.timeout = timeout

    def recv(self, size):
        ready, _, _ = select.select([self.read_fd], [], [], self.timeout)
        if not ready:
            raise TimeoutError("model response deadline exhausted")
        return os.read(self.read_fd, size)

    def sendall(self, content):
        deadline = None if self.timeout is None else time.monotonic() + self.timeout
        offset = 0
        while offset < len(content):
            remaining = None if deadline is None else max(0, deadline - time.monotonic())
            _, ready, _ = select.select([], [self.write_fd], [], remaining)
            if not ready:
                raise TimeoutError("model send deadline exhausted")
            # Bound each blocking write to PIPE_BUF, which select guarantees fits.
            count = os.write(self.write_fd, content[offset:offset + 4096])
            if count <= 0:
                raise EOFError("model pipe closed")
            offset += count

    def close(self):
        for name in ("read_fd", "write_fd"):
            descriptor = getattr(self, name)
            if descriptor is not None:
                os.close(descriptor)
                setattr(self, name, None)


def encode(value):
    content = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if not content or len(content) > MAX_FRAME:
        raise ValueError("RPC frame exceeds size limit")
    return struct.pack("!I", len(content)) + content


def decode(content):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate RPC JSON key")
            result[key] = value
        return result
    def number(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("nonfinite RPC value")
        return value
    def reject(text):
        raise ValueError("nonfinite RPC value")
    return json.loads(content, object_pairs_hook=pairs, parse_float=number, parse_constant=reject)


def receive(sock, buffer, *, deadline=None, clock=time.monotonic):
    """Retain partially received bytes across deadline exceptions."""
    while True:
        if len(buffer) >= 4:
            size = struct.unpack("!I", buffer[:4])[0]
            if not 0 < size <= MAX_FRAME:
                raise ValueError("invalid RPC frame length")
            if len(buffer) >= 4 + size:
                content = bytes(buffer[4:4 + size])
                del buffer[:4 + size]
                return decode(content)
        remaining = None if deadline is None else deadline - clock()
        if remaining is not None and remaining <= 0:
            raise TimeoutError("model response deadline exhausted")
        sock.settimeout(remaining)
        chunk = sock.recv(65536)
        if not chunk:
            raise EOFError("model worker closed its connection")
        buffer.extend(chunk)


class ProcessClient:
    def __init__(self, python, arguments, *, log_path, cwd, startup_seconds=300):
        self.pending = None
        self.sequence = 0
        self.discarded = []
        self.buffer = bytearray()
        self.dead = False
        parent_read, child_write = os.pipe()
        child_read, parent_write = os.pipe()
        parent = PipeChannel(parent_read, parent_write)
        self.sock = parent
        self.process = None
        try:
            with Path(log_path).open("x", encoding="utf-8") as log:
                self.process = subprocess.Popen([str(Path(python).absolute()), "-u", "-B", *arguments,
                    "--read-fd", str(child_read), "--write-fd", str(child_write)],
                    cwd=cwd, pass_fds=(child_read, child_write),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONHASHSEED": "0"})
            os.close(child_read)
            os.close(child_write)
            child_read = child_write = None
            ready = receive(parent, self.buffer, deadline=time.monotonic() + startup_seconds)
            if ready.get("id") != 0 or ready.get("ok") is not True:
                raise RuntimeError(f"model worker startup failed: {ready.get('error')}")
            self.provenance = ready["data"]
        except BaseException:
            for descriptor in (child_read, child_write):
                if descriptor is not None:
                    os.close(descriptor)
            self.close()
            raise

    def request(self, payload, *, deadline):
        if not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
            raise ValueError("finite absolute deadline required")
        if self.dead:
            raise RuntimeError("model worker connection is unusable")
        try:
            if self.pending is not None:
                late = receive(self.sock, self.buffer, deadline=deadline)
                if late.get("id") != self.pending:
                    raise ValueError("late response ID differs")
                self.discarded.append({"id": self.pending, "ok": late.get("ok"),
                                       "error": late.get("error")})
                self.pending = None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("model request deadline exhausted")
            self.sequence += 1
            frame = encode({"id": self.sequence, "data": payload})
            self.sock.settimeout(remaining)
            try:
                self.sock.sendall(frame)
            except BaseException:
                # A partial write cannot safely be resumed as a new frame.
                self._break_connection()
                raise
            self.pending = self.sequence
            response = receive(self.sock, self.buffer, deadline=deadline)
            if response.get("id") != self.pending:
                raise ValueError("model response ID differs")
            self.pending = None
        except TimeoutError:
            # Keep the outstanding ID and receive buffer; never retry this action.
            raise
        except BaseException:
            self._break_connection()
            raise
        if response.get("ok") is not True:
            error = response.get("error", {})
            if error.get("type") == "TimeoutError":
                raise TimeoutError(error.get("message", "model deadline"))
            raise RuntimeError(f"model worker error: {error}")
        return response["data"]

    def _break_connection(self):
        self.dead = True
        self.sock.close()
        if self.process is not None and self.process.poll() is None:
            self.process.kill()

    def close(self):
        self._break_connection()
        if self.process is not None:
            self.process.wait(timeout=10)


class ProcessBackend:
    is_production = True

    def __init__(self, client):
        if client.provenance.get("role") != "llm":
            raise ValueError("LLM worker required")
        self.client = client
        self.provenance = client.provenance
        self.generations = []

    def generate(self, messages, *, max_new_tokens, deadline):
        result = self.client.request({"op": "generate", "messages": messages,
            "max_new_tokens": max_new_tokens, "deadline": deadline}, deadline=deadline)
        self.generations.extend(result["generations"])
        return result["output"]
