"""Serve buffered chat on a fresh IPv4 loopback port until the owner stops it."""

from contextlib import contextmanager, suppress
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import socket
from threading import Thread, Timer
from time import time
from uuid import uuid4

from .__main__ import main
from .worker import MAX_FRAME_BYTES, json_bytes, read_json


class _ChatHandler(BaseHTTPRequestHandler):
    # A single connection owns the resident model at a time. Bound even slow
    # trickles of input so another request or a shutdown can make progress.
    def handle(self):
        def expire():
            with suppress(OSError):
                self.connection.shutdown(socket.SHUT_RDWR)

        timer = Timer(5, expire)
        timer.start()
        try:
            with suppress(OSError):
                super().handle()
        finally:
            timer.cancel()
            timer.join()

    def log_message(self, *args):
        pass  # Keep prompts and request paths out of process logs.

    def reply(self, status, value):
        raw = json_bytes(value)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def fail(self, status, code, message):
        self.reply(status, {"error": {"type": "invalid_request_error" if status < 500 else "server_error",
                                      "code": code, "message": message, "param": None}})

    def valid_host(self):
        if (self.headers.get_all("Host") != [self.server.authority]
                or "Origin" in self.headers):
            self.fail(403, "host", "Use the advertised local address from a non-browser client")
            return False
        return True

    def do_GET(self):
        if not self.valid_host():
            return
        if self.path != "/status":
            return self.fail(404, "path", "Expected /status")
        self.reply(200, {**self.server.binding, **self.server.worker.status()})

    def do_POST(self):
        if not self.valid_host():
            return
        if self.path != "/v1/chat/completions":
            return self.fail(404, "path", "Expected /v1/chat/completions")
        if ("Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers
                or len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"):
            return self.fail(415, "media_type", "Send uncompressed JSON with a content length")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            return self.fail(400, "length", "Expected one decimal content length")
        if len(lengths[0]) > 4 or int(lengths[0]) > MAX_FRAME_BYTES:
            return self.fail(413, "input_limit", "Body exceeds 8192 bytes")
        length = int(lengths[0])
        body = self.rfile.read(length)
        try:
            request = read_json(body)
            if len(body) != length or type(request) is not dict or "model" not in request:
                raise ValueError
        except ValueError:
            return self.fail(400, "input", "Expected a complete JSON object with model")
        request_id = "chatcmpl-" + uuid4().hex
        result = self.server.worker.handle({"operation": "chat", "id": request_id, "request": request})
        if result["outcome"] == "error":
            error = result["error"]
            status = {"unavailable": 429, "invalid_request": 400}.get(error["code"], 500)
            return self.fail(status, **error)
        self.reply(200, {**result["data"], "id": request_id, "created": int(time())})


@contextmanager
def endpoint(worker):
    """Own a loaded LocalWorker for the lifetime of an ephemeral endpoint."""
    if worker.state != "ready" or worker.attempted:
        raise ValueError("use a fresh ready worker")
    with HTTPServer(("127.0.0.1", 0), _ChatHandler) as server:
        server.worker = worker
        server.authority = f"127.0.0.1:{server.server_port}"
        identity = {k: v for k, v in worker.identity.items() if k != "target_id"}
        identity["profile"] = "portable-cpu-http/v1"
        server.binding = {**identity, "target_id": sha256(json_bytes(identity)).hexdigest(),
                          "server_id": worker.server_id, "url": f"http://{server.authority}/v1/chat/completions"}
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .025})
        thread.start()
        try:
            yield dict(server.binding)
        finally:
            server.shutdown()
            thread.join()
            worker.handle({"operation": "stop", "id": worker.server_id})


def _run(worker, source, destination):
    with endpoint(worker) as binding:
        destination.write(json_bytes(binding))
        destination.flush()
        # The process owner controls lifetime by keeping stdin open.
        if source.readline(65) not in (b"", b"stop\n"):
            raise ValueError("expected stop or EOF")


if __name__ == "__main__":
    raise SystemExit(main(description=__doc__, run=_run))
