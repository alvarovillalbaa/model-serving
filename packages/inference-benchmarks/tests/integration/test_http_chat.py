"""T2. HTTP fixtures are independent of any serving package."""

import asyncio
import json
import unittest

from inference_benchmarks.http_chat import capture, SCHEMA


class ChatCapture(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.body = {"object": "chat.completion", "model": "fixture",
                     "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 2, "prompt_tokens": 1, "total_tokens": 3}}
        self.status = 200
        self.received = []
        self.pending = set()

        async def handler(reader, writer):
            self.pending.add(asyncio.current_task())
            try:
                head = await reader.readuntil(b"\r\n\r\n")
                size = int(head.split(b"Content-Length: ")[1].splitlines()[0])
                self.received.append(json.loads(await reader.readexactly(size)))
                if not self.status:
                    await reader.read()
                    return
                raw = json.dumps(self.body).encode()
                writer.write(f"HTTP/1.1 {self.status} ok\r\nContent-Length: {len(raw)}\r\n\r\n".encode() + raw)
                await writer.drain()
            finally:
                writer.close()
                self.pending.remove(asyncio.current_task())

        self.server = await asyncio.start_server(handler, "127.0.0.1", 0)
        self.plan = {"schema": SCHEMA, "target_id": "test", "model": "fixture", "timeout_ms": 1000,
                     "port": self.server.sockets[0].getsockname()[1], "concurrency": 2, "warmup": 1,
                     "requests": [{"id": str(i), "messages": [{"role": "user", "content": "x"}],
                                   "max_tokens": 2} for i in range(3)]}

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        await asyncio.wait_for(asyncio.gather(*self.pending), 2)

    async def test_warmup_and_concurrent_completion(self):
        result = await capture(self.plan)
        self.assertEqual(len(self.received), 3)
        self.assertEqual(result["exchanges"][0]["request"], self.received[0])
        self.assertEqual(result["exchanges"][0]["response"], self.body)
        self.assertEqual(result["summary"]["tokens"]["successful"], 4)
        self.assertEqual(result["summary"]["peak_in_flight"], 2)
        self.assertIsNone(result["summary"]["time_to_first_token_ns"]["p95"])

    async def test_failures_preserved(self):
        for self.status in (429, 200):
            self.body["usage"]["completion_tokens"] = True
            result = await capture(self.plan)
            self.assertEqual(result["summary"]["counts"]["error"], 2)
            self.assertEqual(result["exchanges"][0]["status"], self.status)
            self.assertEqual(result["summary"]["counts"]["unknown_token_counts"], 2)
        self.status = 0
        result = await capture({**self.plan, "timeout_ms": 50})
        self.assertEqual(result["summary"]["counts"]["timeout"], 2)

    async def test_limit_and_pins_before_network(self):
        for field, value in (("concurrency", True), ("warmup", 3), ("port", 0),
                             ("requests", [self.plan["requests"][0]] * 2)):
            with self.assertRaises(ValueError):
                await capture({**self.plan, field: value})
        self.assertEqual(self.received, [])
