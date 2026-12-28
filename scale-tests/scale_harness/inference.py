"""Per-pod model transport. Only the assigned in-cluster TLS service is reachable."""

from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import ssl
from threading import Thread
import time
from typing import Iterator
from urllib.parse import urlsplit

BASE = "http://127.0.0.1:18123"
PATHS = {
    "/v1/chat/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/models",
}


def transport(
    job: dict, events: list[dict], context: ssl.SSLContext
) -> type[BaseHTTPRequestHandler]:
    target = urlsplit(job["endpoint"])
    if (
        target.scheme != "https"
        or not target.hostname
        or not target.hostname.endswith(".svc")
    ):
        raise ValueError("model must use an internal TLS Service")
    host = target.hostname

    class ModelHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass  # Never log request contents or query strings.

        def do_GET(self) -> None:
            if self.path != "/v1/models":
                self.send_error(404)
                return
            self.forward(None)

        def do_POST(self) -> None:
            path = urlsplit(self.path)
            if (
                path.scheme
                or path.netloc
                or path.path not in PATHS
                or path.path == "/v1/models"
            ):
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32 * 1024 * 1024 or self.headers.get(
                    "Transfer-Encoding"
                ):
                    raise ValueError
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict) or data.get("model") != job["model"]:
                    raise ValueError
                if path.path != "/v1/messages/count_tokens":
                    data["temperature"] = 0.0
                    if path.path == "/v1/messages":
                        data.pop("top_p", None)
                self.forward(json.dumps(data, allow_nan=False).encode())
            except (TypeError, ValueError):
                self.send_error(400, "invalid model request")

        def forward(self, body: bytes | None) -> None:
            connection = http.client.HTTPSConnection(
                host, target.port, context=context, timeout=86400
            )
            event = {"begin": time.time(), "status": 0}
            if (
                body is not None
                and urlsplit(self.path).path != "/v1/messages/count_tokens"
            ):
                events.append(event)
            try:
                headers = {"Content-Type": "application/json"}
                if os.environ.get("MODEL_TOKEN"):
                    headers["Authorization"] = "Bearer " + os.environ["MODEL_TOKEN"]
                if "anthropic-version" in self.headers:
                    headers["anthropic-version"] = self.headers["anthropic-version"]
                connection.request(self.command, self.path, body, headers)
                response = connection.getresponse()
                self.send_response(response.status)
                self.send_header(
                    "Content-Type",
                    response.getheader("Content-Type", "application/json"),
                )
                self.send_header("Connection", "close")
                self.end_headers()
                while chunk := response.read1(65536):
                    event.setdefault("first_byte", time.time())
                    self.wfile.write(chunk)
                event["status"] = response.status
            except (OSError, http.client.HTTPException):
                self.close_connection = True
            finally:
                event["end"] = time.time()
                connection.close()

    return ModelHandler


@contextmanager
def observe(job: dict) -> Iterator[list[dict]]:
    events: list[dict] = []
    ctx = ssl.create_default_context(cafile="/etc/aharush-ca/service-ca.crt")
    with ThreadingHTTPServer(
        ("127.0.0.1", 18123), transport(job, events, ctx)
    ) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield events
        finally:
            server.shutdown()
            thread.join()
