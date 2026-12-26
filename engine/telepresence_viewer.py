"""Serve the latest telepresence preview and statistics without a desktop display."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2


class TelepresenceViewer:
    """Keep one JPEG in memory and expose a small HTML, MJPEG, and statistics server."""

    def __init__(self, host, port, stats, role="receiver"):
        """Start the sender or receiver viewer so initialization is visible."""
        self.stats = stats
        self.role = role
        self.condition = threading.Condition()
        self.jpeg = None
        self.sequence = 0
        self.closed = False
        self.started_us = time.monotonic_ns() // 1000
        viewer = self
        html = (Path(__file__).resolve().parents[1] / "assets/telepresence.html").read_bytes()
        html = html.replace(b"__ROLE__", role.encode())

        class Handler(BaseHTTPRequestHandler):
            """Handle the viewer's four read-only HTTP routes."""

            def do_GET(self):
                """Return the page, a statistics snapshot, or the newest encoded frames."""
                path = self.path.split("?", 1)[0]
                if path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.connection.settimeout(5)
                    last_sequence = -1
                    try:
                        while not viewer.closed:
                            with viewer.condition:
                                viewer.condition.wait_for(
                                    lambda: viewer.closed or (
                                        viewer.jpeg is not None and viewer.sequence != last_sequence
                                    ), timeout=1,
                                )
                                if viewer.closed:
                                    break
                                if viewer.jpeg is None or viewer.sequence == last_sequence:
                                    continue
                                jpeg, last_sequence = viewer.jpeg, viewer.sequence
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                            )
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, TimeoutError):
                        pass  # Closing or refreshing the browser ends only this stream.
                    return
                if path == "/":
                    data, content_type = html, "text/html; charset=utf-8"
                elif path == "/stats":
                    data = json.dumps(viewer.snapshot(), allow_nan=False).encode()
                    content_type = "application/json"
                elif path == "/frame.jpg":
                    with viewer.condition:
                        data = viewer.jpeg
                    if data is None:
                        self.send_error(503, "Waiting for the first rendered frame")
                        return
                    content_type = "image/jpeg"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # A browser disconnect must not affect inference.

            def log_message(self, format, *args):
                """Keep repeated image and statistics requests out of the inference log."""
                return

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()

    def publish(self, rgb):
        """Encode each RGB frame once and replace the JPEG shared by all viewers."""
        started = time.perf_counter()
        success, jpeg = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if not success:
            raise RuntimeError("Could not encode the preview")
        self.stats["jpeg_ms"] = (time.perf_counter() - started) * 1000
        with self.condition:
            self.jpeg = jpeg.tobytes()
            self.sequence += 1
            self.condition.notify_all()

    def snapshot(self):
        """Add elapsed rates and last-update age without changing inference statistics."""
        stats = dict(self.stats)
        now_us = time.monotonic_ns() // 1000
        started = stats.get("stream_started_us")
        ended = stats.get("stream_ended_us", now_us)
        elapsed = max((ended - started) / 1e6, 1e-6) if started else None
        stats["role"] = self.role
        stats["receive_fps"] = stats.get("received_packets", 0) / elapsed if elapsed else None
        stats["receive_kbps"] = stats.get("received_bytes", 0) * 8 / elapsed / 1000 if elapsed else None
        stats["send_fps"] = stats.get("sent_packets", 0) / elapsed if elapsed else None
        stats["send_kbps"] = stats.get("sent_bytes", 0) * 8 / elapsed / 1000 if elapsed else None
        stats["uptime_seconds"] = (now_us - self.started_us) / 1e6
        stats["last_update_age_ms"] = (
            (now_us - stats["last_received_us"]) / 1000 if stats.get("last_received_us") else None
        )
        return stats

    def close(self):
        """Wake stream clients and stop the HTTP worker."""
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(timeout=2)
