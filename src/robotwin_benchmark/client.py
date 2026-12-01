"""Small NumPy/ZMQ client compatible with GR00T, requiring no model imports."""

import io
import time

import msgpack
import numpy as np
import zmq

from .cartesian import join14


def encode(value):
    if isinstance(value, np.ndarray):
        buffer = io.BytesIO()
        np.save(buffer, value, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": buffer.getvalue()}
    raise TypeError(type(value))


def decode(value):
    if "__ndarray_class__" in value:
        return np.load(io.BytesIO(value["as_npy"]), allow_pickle=False)
    return value


class PolicyClient:
    def __init__(self, port=5555, timeout_ms=30000, horizon=16):
        self.context = zmq.Context()
        self.port = port
        self.timeout_ms = timeout_ms
        self.horizon = horizon
        self.episode_id = None
        self.step = 0
        self.socket = None
        self.last_request = None
        self.last_error = None

    def request(self, endpoint, data=None):
        if self.socket is None:
            self.socket = self.context.socket(zmq.REQ)
            self.socket.setsockopt(zmq.LINGER, 0)
            self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
            self.socket.connect(f"tcp://127.0.0.1:{self.port}")
        socket = self.socket
        started = time.monotonic()
        diagnostic = dict(
            endpoint=endpoint,
            port=self.port,
            timeout_ms=self.timeout_ms,
            episode_id=self.episode_id,
            step=self.step,
            phase="serialize",
            started_unix=time.time(),
            completed=False,
        )
        self.last_request = diagnostic
        try:
            payload = msgpack.packb({"endpoint": endpoint, "data": data or {}}, default=encode)
            diagnostic["phase"] = "send"
            socket.send(payload)
            diagnostic["send_completed_s"] = time.monotonic() - started
            diagnostic["phase"] = "receive"
            response = socket.recv()
            diagnostic["receive_completed_s"] = time.monotonic() - started
            diagnostic["phase"] = "decode"
            reply = msgpack.unpackb(response, object_hook=decode)
            if isinstance(reply, dict) and "error" in reply:
                raise RuntimeError(reply["error"])
            diagnostic["phase"] = "complete"
            diagnostic["completed"] = True
            return reply
        except Exception as error:
            diagnostic["error_type"] = type(error).__name__
            self.last_error = diagnostic
            self.episode_id = None
            self.step = 0
            socket.close()
            self.socket = None
            raise
        finally:
            diagnostic["elapsed_s"] = time.monotonic() - started

    def reset(
        self,
        episode_id,
        policy_seed=None,
        method_robot_id=None,
        method_context_id=None,
    ):
        self.episode_id = None
        self.step = 0
        options = {"episode_id": episode_id}
        if policy_seed is not None:
            options["policy_seed"] = int(policy_seed)
        if method_robot_id is not None:
            options["method_robot_id"] = int(method_robot_id)
        if method_context_id is not None:
            options["method_context_id"] = int(method_context_id)
        self.request("reset", {"options": options})
        self.episode_id = episode_id

    def action(self, observation):
        if self.episode_id is None:
            raise RuntimeError("Reset required after timeout or episode boundary")
        try:
            action, info = self.request(
                "get_action",
                {
                    "observation": observation,
                    "options": {"episode_id": self.episode_id, "step": self.step},
                },
            )
            if info["episode_id"] != self.episode_id or info["step"] != self.step:
                raise RuntimeError("Stale policy response")
            array = join14(action, action=True)
            if array.shape != (1, self.horizon, 14):
                raise ValueError(array.shape)
            self.step += 1
            return array[0]
        except Exception:
            self.episode_id = None
            self.step = 0
            raise

    def close(self):
        if self.episode_id is not None:
            try:
                self.request(
                    "reset", {"options": {"episode_id": self.episode_id, "close_episode": True}}
                )
            except Exception:
                pass
        self.episode_id = None
        self.step = 0
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        self.context.term()
