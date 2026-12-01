"""Exercise the original reset/get_action wire protocol with a loopback service."""
from importlib.util import find_spec
import threading
import unittest

import numpy as np


@unittest.skipUnless(find_spec("zmq") and find_spec("msgpack"), "requires the optional policy transport")
class WireTests(unittest.TestCase):
    def test_reset_prediction_and_close(self):
        import msgpack
        import zmq
        from robotwin_benchmark.cartesian import CAMERAS, policy_observation, split14
        from robotwin_benchmark.client import PolicyClient, decode, encode

        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, 3000)
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        expected = np.arange(16 * 14, dtype=np.float32).reshape(1, 16, 14)
        seen, errors = [], []

        def serve():
            try:
                for _ in range(3):
                    msg = msgpack.unpackb(socket.recv(), object_hook=decode)
                    seen.append(msg)
                    reply = {}
                    if msg["endpoint"] == "get_action":
                        reply = [split14(expected, action=True), msg["data"]["options"]]
                    socket.send(msgpack.packb(reply, default=encode))
            except Exception as error:
                errors.append(error)

        worker = threading.Thread(target=serve)
        worker.start()
        client = PolicyClient(port, timeout_ms=2000)
        try:
            client.reset("test", policy_seed=5, method_robot_id=2, method_context_id=6)
            obs = policy_observation({k: np.zeros((96, 96, 3), np.uint8) for k in CAMERAS},
                                     np.zeros(14), "lift")
            predicted = client.action(obs)
            np.testing.assert_array_equal(predicted, expected[0])
        finally:
            client.close()
            worker.join(timeout=4)
            socket.close()
            context.term()
        self.assertFalse(errors)
        self.assertEqual([m["endpoint"] for m in seen], ["reset", "get_action", "reset"])
        self.assertEqual(seen[0]["data"]["options"], dict(episode_id="test", policy_seed=5,
                                                           method_robot_id=2, method_context_id=6))
        self.assertEqual(seen[1]["data"]["options"]["step"], 0)
        self.assertEqual(seen[1]["data"]["observation"]["video"]["cam_high"].shape, (1,1,96,96,3))
        self.assertTrue(seen[-1]["data"]["options"]["close_episode"])


if __name__ == "__main__":
    unittest.main()
