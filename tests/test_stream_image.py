from __future__ import annotations

import base64
import inspect
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import scripts.stream_image as stream_image
from scripts.stream_image import is_final_event


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "stream_image.py"
ONE_PIXEL_PNG = base64.b64encode(
    ONE_PIXEL_PNG_BYTES := base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
).decode("ascii")
MIB = 1024 * 1024
TOTAL_RESPONSE_LIMIT = 256 * MIB
SSE_EVENT_LIMIT = 96 * MIB
ERROR_PREVIEW_LIMIT = MIB


class _ByteResponse:
    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = chunks

    def iter_bytes(self) -> Iterator[bytes]:
        yield from self._chunks


class _Server:
    def __init__(
        self,
        response_body: bytes,
        content_type: str | None,
        image_body: bytes | None = None,
        image_content_type: str = "image/png",
        status_code: int = 200,
        response_tail: bytes | None = None,
        tail_release: threading.Event | None = None,
        response_headers: dict[str, str] | None = None,
        abrupt_chunked: bool = False,
    ) -> None:
        self.paths: list[str] = []
        self.post_authorizations: list[str | None] = []
        self.get_paths: list[str] = []
        self.get_authorizations: list[str | None] = []
        self.response_body = response_body
        self.content_type = content_type
        self.image_body = image_body
        self.image_content_type = image_content_type
        self.status_code = status_code
        self.response_tail = response_tail
        self.tail_release = tail_release
        self.response_headers = response_headers or {}
        self.abrupt_chunked = abrupt_chunked
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                owner.paths.append(self.path)
                owner.post_authorizations.append(self.headers.get("Authorization"))
                content_length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(content_length)
                if owner.abrupt_chunked:
                    self.protocol_version = "HTTP/1.1"
                self.send_response(owner.status_code)
                if owner.content_type is not None:
                    self.send_header("Content-Type", owner.content_type)
                for key, value in owner.response_headers.items():
                    self.send_header(key, value)
                if owner.abrupt_chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                self.end_headers()
                if owner.abrupt_chunked:
                    chunk = owner.response_body
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(owner.response_body)
                self.wfile.flush()
                if owner.tail_release is not None:
                    owner.tail_release.wait(timeout=10)
                    if owner.response_tail is not None:
                        self.wfile.write(owner.response_tail)
                        self.wfile.flush()

            def do_GET(self) -> None:
                owner.get_paths.append(self.path)
                owner.get_authorizations.append(self.headers.get("Authorization"))
                if owner.image_body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", owner.image_content_type)
                self.end_headers()
                self.wfile.write(owner.image_body)

            def log_message(self, _format: str, *args: object) -> None:
                return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )

    @property
    def base_url(self) -> str:
        host, port = self.httpd.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_Server":
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _run_script(
    base_url: str,
    out_dir: Path,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "GENIMG2_BASE_URL": base_url,
            "GENIMG2_API_KEY": "test-key",
        }
    )
    env.pop("IMAGE_MODEL_GO_API_KEY", None)
    env.pop("OPENAI_API_KEY", None)
    command = [
            sys.executable,
            str(SCRIPT),
            "--prompt",
            "test image",
            "--out-dir",
            str(out_dir),
            "--basename",
            "test",
            "--partial-images",
            "0",
        ]
    if extra_args:
        command.extend(extra_args)
    return subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )


@dataclass(frozen=True)
class _RunCase:
    process: subprocess.CompletedProcess[str]
    files: tuple[str, ...]
    manifest: dict[str, object]


def _run_case(
    body: bytes,
    content_type: str | None,
    status_code: int = 200,
) -> _RunCase:
    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = Path(temp_dir)
        with _Server(body, content_type, status_code=status_code) as server:
            process = _run_script(f"{server.base_url}/v1", out_dir)
        files = tuple(sorted(path.name for path in out_dir.glob("test-*.png")))
        manifest = json.loads(
            (out_dir / "test-manifest.json").read_text(encoding="utf-8")
        )
    return _RunCase(process=process, files=files, manifest=manifest)


@dataclass(frozen=True)
class _ProtocolCase:
    process: subprocess.CompletedProcess[str]
    manifest: dict[str, object] | None


def _run_protocol_case(body: bytes, content_type: str | None) -> _ProtocolCase:
    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = Path(temp_dir)
        with _Server(body, content_type) as server:
            process = _run_script(f"{server.base_url}/v1", out_dir)
        manifest_path = out_dir / "test-manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else None
        )
    return _ProtocolCase(process=process, manifest=manifest)


class _DelayedStream:
    def __init__(
        self,
        process: subprocess.Popen[str],
        tail_release: threading.Event,
    ) -> None:
        self.process = process
        self._tail_release = tail_release
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stdout_thread.start()

    def _read_stdout(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def read_until(self, marker: str, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        lines: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"Timed out waiting for {marker!r}; got {''.join(lines)!r}")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise AssertionError(
                    f"Timed out waiting for {marker!r}; got {''.join(lines)!r}"
                ) from exc
            if line is None:
                raise AssertionError(
                    f"Process exited before {marker!r}; got {''.join(lines)!r}"
                )
            lines.append(line)
            if marker in line:
                return "".join(lines)

    def release_tail(self) -> None:
        self._tail_release.set()

    def close(self) -> None:
        self._tail_release.set()
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=5)
        self._stdout_thread.join(timeout=5)
        if self.process.stdout is not None:
            self.process.stdout.close()
        if self.process.stderr is not None:
            self.process.stderr.close()


@contextmanager
def _start_delayed_stream(
    event: dict[str, object],
    content_type: str,
) -> Iterator[_DelayedStream]:
    first_frame = f"data: {json.dumps(event)}\n\n".encode("utf-8")
    tail_release = threading.Event()
    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = Path(temp_dir)
        with _Server(
            first_frame,
            content_type,
            response_tail=b"data: [DONE]\n\n",
            tail_release=tail_release,
        ) as server:
            env = os.environ.copy()
            env.update(
                {
                    "GENIMG2_BASE_URL": f"{server.base_url}/v1",
                    "GENIMG2_API_KEY": "test-key",
                }
            )
            env.pop("IMAGE_MODEL_GO_API_KEY", None)
            env.pop("OPENAI_API_KEY", None)
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--prompt",
                    "test image",
                    "--out-dir",
                    str(out_dir),
                    "--basename",
                    "test",
                    "--partial-images",
                    "0",
                ],
                cwd=ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=1,
            )
            stream = _DelayedStream(process, tail_release)
            try:
                yield stream
            finally:
                stream.close()


class StreamParsingTests(unittest.TestCase):
    def _compat_lines(
        self,
        lines: list[str],
        *,
        total_limit: int,
        event_limit: int = SSE_EVENT_LIMIT,
    ):
        parameters = inspect.signature(stream_image.iter_sse_lines).parameters
        self.assertIn("total_limit", parameters)
        self.assertIn("event_limit", parameters)
        return stream_image.iter_sse_lines(
            lines,
            total_limit=total_limit,
            event_limit=event_limit,
        )

    def test_response_limit_defaults_to_256_mib_and_allows_boundary(self) -> None:
        configured_limit = getattr(stream_image, "MAX_RESPONSE_BYTES", None)
        reader = getattr(stream_image, "iter_limited_response_lines", None)
        self.assertEqual(configured_limit, TOTAL_RESPONSE_LIMIT)
        self.assertIsNotNone(reader, "iter_limited_response_lines is missing")
        response = _ByteResponse(iter((b"abc\n", b"def\n")))

        lines = list(reader(response, 8))

        self.assertEqual(lines, ["abc", "def"])

    def test_response_limit_rejects_configured_boundary_plus_one_byte(self) -> None:
        configured_limit = getattr(stream_image, "MAX_RESPONSE_BYTES", None)
        reader = getattr(stream_image, "iter_limited_response_lines", None)
        error_type = getattr(stream_image, "ResponseLimitError", None)
        self.assertEqual(configured_limit, TOTAL_RESPONSE_LIMIT)
        self.assertIsNotNone(reader, "iter_limited_response_lines is missing")
        self.assertIsNotNone(error_type, "ResponseLimitError is missing")

        with self.assertRaisesRegex(error_type, "256 MiB"):
            for _ in reader(
                _ByteResponse(iter((b"abc\n", b"def\n", b"x"))),
                8,
            ):
                pass

    def test_limited_reader_handles_crlf_split_across_chunks(self) -> None:
        response = _ByteResponse(iter((b"abc\r", b"\ndef\r", b"\n")))

        lines = list(stream_image.iter_limited_response_lines(response, 10))

        self.assertEqual(lines, ["abc", "def"])

    def test_limited_reader_handles_utf8_code_point_split_across_chunks(self) -> None:
        response = _ByteResponse(iter((b"\xc3", b"\xa9\n")))

        lines = list(stream_image.iter_limited_response_lines(response, 3))

        self.assertEqual(lines, ["\u00e9"])

    def test_sse_records_distinguish_framed_data_from_raw_json(self) -> None:
        parser = getattr(stream_image, "iter_sse_records", None)
        record_type = getattr(stream_image, "SSERecord", None)
        self.assertIsNotNone(parser, "iter_sse_records is missing")
        self.assertIsNotNone(record_type, "SSERecord is missing")

        framed = list(parser(["data: {}", ""]))
        raw = list(parser(["{}"]))

        self.assertEqual(framed, [record_type(None, "{}", True)])
        self.assertEqual(raw, [record_type(None, "{}", False)])

    def test_sse_event_limit_defaults_to_96_mib_and_allows_boundary(self) -> None:
        configured_limit = getattr(stream_image, "MAX_SSE_EVENT_BYTES", None)
        parser = getattr(stream_image, "iter_sse_records", None)
        self.assertEqual(configured_limit, SSE_EVENT_LIMIT)
        self.assertIsNotNone(parser, "iter_sse_records is missing")

        record = next(
            iter(
                parser(
                    ["data:  \t\u00e9", "data: x", ""],
                    event_limit=6,
                )
            )
        )

        self.assertTrue(record.framed)
        self.assertEqual(record.data, " \t\u00e9\nx")

    def test_sse_event_limit_rejects_configured_boundary_plus_one_byte(self) -> None:
        configured_limit = getattr(stream_image, "MAX_SSE_EVENT_BYTES", None)
        parser = getattr(stream_image, "iter_sse_records", None)
        error_type = getattr(stream_image, "ResponseLimitError", None)
        self.assertEqual(configured_limit, SSE_EVENT_LIMIT)
        self.assertIsNotNone(parser, "iter_sse_records is missing")
        self.assertIsNotNone(error_type, "ResponseLimitError is missing")

        with self.assertRaisesRegex(error_type, "96 MiB"):
            list(
                parser(
                    ["data:  \t\u00e9", "data: x", ""],
                    event_limit=5,
                )
            )

    def test_compat_line_wrapper_preserves_tuple_contract(self) -> None:
        records = list(stream_image.iter_sse_lines(["data: {}", ""]))

        self.assertEqual(records, [(None, "{}")])

    def test_compat_line_wrapper_allows_raw_boundary(self) -> None:
        records = list(
            self._compat_lines(["abc", "def"], total_limit=7)
        )

        self.assertEqual(records, [(None, "abc\ndef")])

    def test_compat_line_wrapper_rejects_raw_boundary_plus_one(self) -> None:
        with self.assertRaisesRegex(stream_image.ResponseLimitError, "256 MiB"):
            list(self._compat_lines(["abc", "defg"], total_limit=7))

    def test_compat_line_wrapper_counts_empty_line_and_lf_at_boundary(self) -> None:
        lines = ["", "{}"]
        total = len("\n".join(lines).encode("utf-8"))

        records = list(self._compat_lines(lines, total_limit=total))

        self.assertEqual(records, [(None, "{}")])

    def test_compat_line_wrapper_rejects_empty_line_and_lf_plus_one(self) -> None:
        lines = ["", "{}"]
        total = len("\n".join(lines).encode("utf-8"))

        with self.assertRaisesRegex(stream_image.ResponseLimitError, "256 MiB"):
            list(self._compat_lines(lines, total_limit=total - 1))

    def test_compat_line_wrapper_counts_metadata_and_lf_at_boundary(self) -> None:
        lines = [
            ": keep",
            "id: 1",
            "retry: 1",
            "event: ping",
            "data: {}",
            "",
        ]
        total = len("\n".join(lines).encode("utf-8"))

        records = list(self._compat_lines(lines, total_limit=total))

        self.assertEqual(records, [("ping", "{}")])

    def test_compat_line_wrapper_rejects_metadata_and_lf_plus_one(self) -> None:
        lines = [
            ": keep",
            "id: 1",
            "retry: 1",
            "event: ping",
            "data: {}",
            "",
        ]
        total = len("\n".join(lines).encode("utf-8"))

        with self.assertRaisesRegex(stream_image.ResponseLimitError, "256 MiB"):
            list(self._compat_lines(lines, total_limit=total - 1))

    def test_compat_line_wrapper_enforces_framed_event_limit(self) -> None:
        with self.assertRaisesRegex(stream_image.ResponseLimitError, "96 MiB"):
            list(
                self._compat_lines(
                    ["data:  \t\u00e9", "data: x", ""],
                    total_limit=32,
                    event_limit=5,
                )
            )


class StreamImageCliTests(unittest.TestCase):
    def _assert_structured_encoding_failure(
        self,
        body: bytes,
        content_type: str,
    ) -> None:
        case = _run_protocol_case(body, content_type)

        self.assertEqual(case.process.returncode, 1)
        self.assertNotIn("Traceback", case.process.stderr)
        self.assertIn("InvalidResponseEncoding", case.process.stderr)
        self.assertIsNotNone(case.manifest)
        assert case.manifest is not None
        self.assertTrue(case.manifest["protocol_error_seen"])
        errors = case.manifest["errors"]
        self.assertIsInstance(errors, list)
        assert isinstance(errors, list)
        self.assertEqual(errors[-1]["error"], "InvalidResponseEncoding")

    def test_origin_base_url_adds_v1_api_prefix(self) -> None:
        event = {
            "object": "image.generation.result",
            "data": [{"b64_json": ONE_PIXEL_PNG}],
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(server.base_url, Path(temp_dir))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(server.paths, ["/v1/images/generations"])

    def test_basename_cannot_escape_output_directory(self) -> None:
        event = {
            "object": "image.generation.result",
            "data": [{"b64_json": ONE_PIXEL_PNG}],
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            out_dir = root / "out"
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(
                    f"{server.base_url}/v1",
                    out_dir,
                    ["--basename", "../escape"],
                )
            escaped_path = root / "escape-final.png"

        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(escaped_path.exists())
        self.assertIn("basename", result.stderr.lower())

    def test_top_level_completed_event_saves_final_image(self) -> None:
        event = {
            "type": "image_generation.completed",
            "b64_json": ONE_PIXEL_PNG,
            "url": "https://example.test/generated.png",
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_path = out_dir / "test-final.png"
            final_exists = final_path.exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)
        self.assertIn('"type": "final_ready"', result.stdout)

    def test_conflicting_object_and_type_accepts_explicit_completed_label(self) -> None:
        event = {
            "object": "image.generation.chunk",
            "type": "image_generation.completed",
            "b64_json": ONE_PIXEL_PNG,
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_bytes = (out_dir / "test-final.png").read_bytes() if result.returncode == 0 else b""

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)

    def test_failed_label_overrides_conflicting_completed_label(self) -> None:
        event = {
            "object": "image.generation.failed",
            "type": "image_generation.completed",
            "b64_json": ONE_PIXEL_PNG,
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("StreamError", result.stderr)

    def test_sse_event_field_can_identify_final_without_done_marker(self) -> None:
        event = {"b64_json": ONE_PIXEL_PNG}
        response_body = (
            "event: image_generation.completed\n"
            f"data: {json.dumps(event)}\n\n"
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_bytes = (out_dir / "test-final.png").read_bytes() if result.returncode == 0 else b""

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)

    def test_data_object_completed_event_saves_final_image(self) -> None:
        event = {
            "type": "response.completed",
            "data": {"b64_json": ONE_PIXEL_PNG},
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_bytes = (out_dir / "test-final.png").read_bytes() if result.returncode == 0 else b""

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)

    def test_output_list_completed_event_saves_final_image(self) -> None:
        event = {
            "type": "response.completed",
            "output": [{"type": "image", "b64_json": ONE_PIXEL_PNG}],
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_bytes = (out_dir / "test-final.png").read_bytes() if result.returncode == 0 else b""

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)

    def test_identical_sibling_images_are_each_saved_as_final(self) -> None:
        event = {
            "type": "image_generation.completed",
            "data": [
                {"b64_json": ONE_PIXEL_PNG},
                {"b64_json": ONE_PIXEL_PNG},
            ],
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            first_exists = (out_dir / "test-final.png").exists()
            second_exists = (out_dir / "test-final-2.png").exists()
            partial_exists = (out_dir / "test-partial-0.png").exists()
            manifest = json.loads(
                (out_dir / "test-manifest.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(first_exists)
        self.assertTrue(second_exists)
        self.assertFalse(partial_exists)
        self.assertEqual(len(manifest["saved"]), 2)

    def test_unlabeled_multi_image_batch_promotes_each_image_as_final(self) -> None:
        event = {
            "data": [
                {"b64_json": ONE_PIXEL_PNG},
                {"b64_json": ONE_PIXEL_PNG},
            ],
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir, ["--n", "2"])
            first_exists = (out_dir / "test-final.png").exists()
            second_exists = (out_dir / "test-final-2.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(first_exists)
        self.assertTrue(second_exists)

    def test_url_only_completed_event_downloads_final_image(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(b"", "text/event-stream", image_body=ONE_PIXEL_PNG_BYTES) as server:
                signed_secret = "signed-secret-123"
                signed_path_secret = "path-secret-456"
                event = {
                    "type": "image_generation.completed",
                    "data": [
                        {
                            "url": (
                                f"{server.base_url}/{signed_path_secret}/generated.png"
                                f"?token={signed_secret}"
                            )
                        }
                    ],
                }
                server.response_body = (
                    f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
                )
                result = _run_script(f"{server.base_url}/v1", out_dir)
                manifest_text = (out_dir / "test-manifest.json").read_text(encoding="utf-8")
            final_bytes = (out_dir / "test-final.png").read_bytes() if result.returncode == 0 else b""

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)
        self.assertEqual(
            server.get_paths,
            [f"/{signed_path_secret}/generated.png?token={signed_secret}"],
        )
        self.assertNotIn(signed_secret, result.stdout)
        self.assertNotIn(signed_secret, manifest_text)
        self.assertNotIn(signed_path_secret, result.stdout)
        self.assertNotIn(signed_path_secret, manifest_text)
        self.assertEqual(server.get_authorizations, [None])

    def test_url_with_userinfo_is_rejected_before_download(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(b"", "text/event-stream", image_body=ONE_PIXEL_PNG_BYTES) as server:
                credential_url = server.base_url.replace("http://", "http://user:pass@", 1)
                event = {
                    "type": "image_generation.completed",
                    "data": [{"url": f"{credential_url}/generated.png"}],
                }
                server.response_body = (
                    f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
                )
                result = _run_script(f"{server.base_url}/v1", out_dir)

        self.assertEqual(result.returncode, 1)
        self.assertEqual(server.get_paths, [])
        self.assertIn("credential-free", result.stderr)

    def test_valid_image_bytes_override_inaccurate_download_mime(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(
                b"",
                "text/event-stream",
                image_body=ONE_PIXEL_PNG_BYTES,
                image_content_type="image/jpeg",
            ) as server:
                event = {
                    "type": "image_generation.completed",
                    "data": [{"url": f"{server.base_url}/generated.jpg"}],
                }
                server.response_body = (
                    f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
                )
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_bytes = (out_dir / "test-final.png").read_bytes() if result.returncode == 0 else b""

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)

    def test_image_payload_error_redacts_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(
                b"",
                "text/event-stream",
                image_body=b"not-an-image",
                image_content_type="application/test-key",
            ) as server:
                event = {
                    "type": "image_generation.completed",
                    "data": [{"url": f"{server.base_url}/generated.png"}],
                }
                server.response_body = (
                    f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
                )
                result = _run_script(f"{server.base_url}/v1", out_dir)
            manifest_text = (out_dir / "test-manifest.json").read_text(encoding="utf-8")

        self.assertEqual(result.returncode, 1)
        self.assertNotIn("test-key", result.stderr)
        self.assertNotIn("test-key", manifest_text)

    def test_requested_output_format_must_match_image_bytes(self) -> None:
        event = {
            "type": "image_generation.completed",
            "b64_json": ONE_PIXEL_PNG,
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(
                    f"{server.base_url}/v1",
                    out_dir,
                    ["--output-format", "jpeg"],
                )
            final_exists = (out_dir / "test-final.jpg").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("Requested image format jpeg", result.stderr)

    def test_json_success_response_saves_final_image(self) -> None:
        response_body = json.dumps(
            {"data": [{"b64_json": ONE_PIXEL_PNG}]}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_bytes = (out_dir / "test-final.png").read_bytes() if result.returncode == 0 else b""

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)

    def test_error_false_does_not_block_json_success(self) -> None:
        response_body = json.dumps(
            {"error": False, "data": [{"b64_json": ONE_PIXEL_PNG}]}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_bytes = (out_dir / "test-final.png").read_bytes() if result.returncode == 0 else b""

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)

    def test_json_failed_event_with_image_is_not_final(self) -> None:
        response_body = json.dumps(
            {
                "type": "image_generation.failed",
                "data": [{"b64_json": ONE_PIXEL_PNG}],
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("StreamError", result.stderr)

    def test_json_failed_status_with_image_is_not_final(self) -> None:
        response_body = json.dumps(
            {
                "status": "failed",
                "data": [{"b64_json": ONE_PIXEL_PNG}],
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("StreamError", result.stderr)

    def test_text_plain_json_success_is_sniffed(self) -> None:
        response_body = json.dumps(
            {"data": [{"b64_json": ONE_PIXEL_PNG}]}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/plain") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_missing_content_type_sse_success_is_sniffed(self) -> None:
        event = {"type": "image_generation.completed", "b64_json": ONE_PIXEL_PNG}
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, None) as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_text_plain_sse_starting_with_id_is_sniffed(self) -> None:
        event = {"type": "image_generation.completed", "b64_json": ONE_PIXEL_PNG}
        response_body = (
            "id: generation-1\n"
            f"data: {json.dumps(event)}\n\n"
            "data: [DONE]\n\n"
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/plain") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_application_json_header_with_sse_body_is_sniffed(self) -> None:
        event = {"type": "image_generation.completed", "b64_json": ONE_PIXEL_PNG}
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_raw_json_labeled_sse_uses_json_final_semantics(self) -> None:
        body = json.dumps(
            {"object": "list", "data": [{"b64_json": ONE_PIXEL_PNG}]}
        ).encode()
        case = _run_case(body, "text/event-stream")

        self.assertEqual(case.process.returncode, 0, case.process.stderr)

    def test_sse_labeled_json_emits_final_ready_before_delayed_done(self) -> None:
        event = {
            "type": "image_generation.completed",
            "b64_json": ONE_PIXEL_PNG,
        }
        with _start_delayed_stream(event, "application/json") as stream:
            first_line = stream.read_until('"type": "final_ready"', timeout=2)
            self.assertIn('"type": "final_ready"', first_line)
            stream.release_tail()
            self.assertEqual(stream.process.wait(timeout=5), 0)

    def test_generic_completed_emits_final_ready_before_delayed_done(self) -> None:
        event = {"status": "completed", "b64_json": ONE_PIXEL_PNG}
        with _start_delayed_stream(event, "text/event-stream") as stream:
            first_line = stream.read_until('"type": "final_ready"', timeout=2)
            self.assertIn('"type": "final_ready"', first_line)
            stream.release_tail()
            self.assertEqual(stream.process.wait(timeout=5), 0)

    def test_event_stream_header_with_raw_json_body_is_sniffed(self) -> None:
        response_body = json.dumps(
            {"data": [{"b64_json": ONE_PIXEL_PNG}]}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_empty_bom_and_invalid_unframed_bodies_keep_old_errors(self) -> None:
        cases = (
            ("empty_json", b"", "application/json", "InvalidJSONResponse"),
            ("empty_plain", b"", "text/plain", "UnexpectedContentType"),
            ("bom_json", b"\xef\xbb\xbf", "application/json", "InvalidJSONResponse"),
            ("bom_plain", b"\xef\xbb\xbf", "text/plain", "UnexpectedContentType"),
            ("invalid_json", b"{", "application/json", "InvalidJSONResponse"),
        )
        for name, body, content_type, expected_error in cases:
            with self.subTest(name=name):
                case = _run_case(body, content_type)
                errors = case.manifest["errors"]
                self.assertIsInstance(errors, list)
                assert isinstance(errors, list)

                self.assertEqual(case.process.returncode, 1)
                self.assertNotIn('"type": "response_started"', case.process.stdout)
                self.assertIsNone(case.manifest["response_mode"])
                self.assertEqual(errors[0]["error"], expected_error)

    def test_comment_and_event_only_streams_override_mislabeled_headers(self) -> None:
        for body_name, body in (
            ("comment", b": keepalive\n\n"),
            ("event_only", b"event: ping\n\n"),
        ):
            for content_type in ("application/json", "text/plain"):
                with self.subTest(body=body_name, content_type=content_type):
                    case = _run_case(body, content_type)

                    self.assertEqual(case.process.returncode, 1)
                    self.assertIn('"type": "response_started"', case.process.stdout)
                    self.assertEqual(case.manifest["response_mode"], "sse")
                    self.assertEqual(case.manifest["errors"], [])
                    self.assertFalse(case.manifest["protocol_error_seen"])
                    self.assertIn("NoFinalImageSaved", case.process.stderr)

    def test_empty_data_event_keeps_sse_mode_when_labeled_json(self) -> None:
        case = _run_case(b"data:\n\n", "application/json")
        errors = case.manifest["errors"]
        self.assertIsInstance(errors, list)
        assert isinstance(errors, list)

        self.assertEqual(case.process.returncode, 1)
        self.assertIn('"type": "response_started"', case.process.stdout)
        self.assertEqual(case.manifest["response_mode"], "sse")
        self.assertEqual(errors[0]["error"], "InvalidStreamEvent")
        self.assertTrue(case.manifest["protocol_error_seen"])
        self.assertIn("NoFinalImageSaved", case.process.stderr)

    def test_invalid_raw_body_labeled_sse_keeps_stream_error_semantics(self) -> None:
        case = _run_case(b"not-json", "text/event-stream")
        errors = case.manifest["errors"]
        self.assertIsInstance(errors, list)
        assert isinstance(errors, list)

        self.assertEqual(case.process.returncode, 1)
        self.assertIn('"type": "response_started"', case.process.stdout)
        self.assertEqual(case.manifest["response_mode"], "sse")
        self.assertEqual(errors[0]["error"], "InvalidStreamEvent")
        self.assertTrue(case.manifest["protocol_error_seen"])
        self.assertIn("NoFinalImageSaved", case.process.stderr)

    def test_invalid_utf8_before_lf_is_a_structured_failure(self) -> None:
        self._assert_structured_encoding_failure(
            b"data: \xff\n\n",
            "text/event-stream",
        )

    def test_invalid_utf8_in_eof_pending_is_a_structured_failure(self) -> None:
        self._assert_structured_encoding_failure(
            b'{"value":"\xff"}',
            "application/json",
        )

    def test_nested_whitelisted_image_containers_are_expanded(self) -> None:
        response_body = json.dumps(
            {"result": {"images": [{"b64_json": ONE_PIXEL_PNG}]}}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_response_output_wrapper_is_expanded(self) -> None:
        response_body = json.dumps(
            {"response": {"output": [{"b64_json": ONE_PIXEL_PNG}]}}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_direct_input_image_node_is_not_generated_output(self) -> None:
        response_body = json.dumps(
            {
                "type": "response.completed",
                "output": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{ONE_PIXEL_PNG}",
                    }
                ],
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)

    def test_root_input_image_node_is_not_generated_output(self) -> None:
        response_body = json.dumps(
            {
                "type": "input_image",
                "image": f"data:image/png;base64,{ONE_PIXEL_PNG}",
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)

    def test_text_to_image_wrapper_is_expanded(self) -> None:
        response_body = json.dumps(
            {
                "type": "response.completed",
                "output": [
                    {
                        "type": "text_to_image",
                        "images": [{"b64_json": ONE_PIXEL_PNG}],
                    }
                ],
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_failed_sibling_does_not_discard_successful_image(self) -> None:
        response_body = json.dumps(
            {
                "data": [
                    {"b64_json": ONE_PIXEL_PNG},
                    {
                        "status": "failed",
                        "error": {"message": "second image failed"},
                    },
                ]
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()
            manifest_text = (out_dir / "test-manifest.json").read_text(encoding="utf-8")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)
        self.assertIn("ImageItemError", manifest_text)

    def test_failed_container_branch_does_not_discard_successful_image(self) -> None:
        response_body = json.dumps(
            {
                "data": [{"b64_json": ONE_PIXEL_PNG}],
                "result": {
                    "status": "failed",
                    "error": {"message": "secondary branch failed"},
                },
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()
            manifest_text = (out_dir / "test-manifest.json").read_text(encoding="utf-8")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)
        self.assertIn("ImageItemError", manifest_text)

    def test_child_partial_overrides_inherited_completed_wrapper(self) -> None:
        body = json.dumps(
            {
                "result": {
                    "type": "image_generation.completed",
                    "images": [
                        {
                            "type": "image_generation.partial_image",
                            "b64_json": ONE_PIXEL_PNG,
                        }
                    ],
                }
            }
        ).encode()
        case = _run_case(body, "application/json")
        self.assertEqual(case.process.returncode, 1)
        self.assertEqual(case.files, ("test-partial-0.png",))

    def test_wrapper_url_does_not_hide_nested_image(self) -> None:
        body = json.dumps(
            {
                "result": {
                    "url": "/job/metadata",
                    "images": [{"b64_json": ONE_PIXEL_PNG}],
                }
            }
        ).encode()
        case = _run_case(body, "application/json")
        self.assertEqual(case.process.returncode, 0, case.process.stderr)
        self.assertIn("test-final.png", case.files)

    def test_root_image_and_failed_sibling_are_both_recorded(self) -> None:
        body = json.dumps(
            {
                "b64_json": ONE_PIXEL_PNG,
                "data": [{"status": "failed", "message": "failed sibling"}],
            }
        ).encode()
        case = _run_case(body, "application/json")
        self.assertEqual(case.process.returncode, 0, case.process.stderr)
        self.assertTrue(
            any(error["error"] == "ImageItemError" for error in case.manifest["errors"])
        )

    def test_identical_root_and_nested_image_is_emitted_once(self) -> None:
        body = json.dumps(
            {
                "b64_json": ONE_PIXEL_PNG,
                "images": [{"b64_json": ONE_PIXEL_PNG}],
            }
        ).encode()
        case = _run_case(body, "application/json")
        self.assertEqual(case.process.returncode, 0, case.process.stderr)
        self.assertEqual(case.files, ("test-final.png",))
        self.assertEqual(len(case.manifest["saved"]), 1)

    def test_manifest_item_type_is_inherited_first_and_stable_unique(self) -> None:
        body = json.dumps(
            {
                "result": {
                    "type": "image_generation.completed",
                    "images": [
                        {
                            "object": "image.generation.chunk",
                            "type": "image_generation.completed",
                            "b64_json": ONE_PIXEL_PNG,
                        }
                    ],
                }
            }
        ).encode()
        case = _run_case(body, "application/json")
        self.assertEqual(case.process.returncode, 0, case.process.stderr)
        self.assertEqual(
            case.manifest["saved"][0]["item_type"],
            "image_generation.completed | image.generation.chunk",
        )

    def test_inherited_completion_sets_final_event_seen(self) -> None:
        event = {
            "result": {
                "type": "image_generation.completed",
                "images": [{"b64_json": ONE_PIXEL_PNG}],
            }
        }
        body = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
        case = _run_case(body, "text/event-stream")
        self.assertEqual(case.process.returncode, 0, case.process.stderr)
        self.assertTrue(case.manifest["final_event_seen"])

    def test_partial_image_item_in_json_is_not_final(self) -> None:
        response_body = json.dumps(
            {
                "data": [
                    {
                        "type": "image_generation.partial_image",
                        "b64_json": ONE_PIXEL_PNG,
                    }
                ]
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()
            partial_exists = (out_dir / "test-partial-0.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertTrue(partial_exists)

    def test_processing_image_item_in_json_is_not_final(self) -> None:
        response_body = json.dumps(
            {
                "data": [
                    {
                        "status": "processing",
                        "b64_json": ONE_PIXEL_PNG,
                    }
                ]
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)

    def test_completed_and_partial_items_are_saved_separately(self) -> None:
        response_body = json.dumps(
            {
                "data": [
                    {
                        "type": "image_generation.completed",
                        "b64_json": ONE_PIXEL_PNG,
                    },
                    {
                        "type": "image_generation.partial_image",
                        "b64_json": ONE_PIXEL_PNG,
                    },
                ]
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()
            extra_final_exists = (out_dir / "test-final-2.png").exists()
            partial_exists = (out_dir / "test-partial-0.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)
        self.assertFalse(extra_final_exists)
        self.assertTrue(partial_exists)

    def test_partial_text_to_image_wrapper_is_not_final(self) -> None:
        response_body = json.dumps(
            {
                "output": [
                    {
                        "type": "text_to_image",
                        "status": "partial",
                        "images": [{"b64_json": ONE_PIXEL_PNG}],
                    }
                ]
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()
            partial_exists = (out_dir / "test-partial-0.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertTrue(partial_exists)

    def test_nested_failed_status_blocks_json_image(self) -> None:
        response_body = json.dumps(
            {
                "result": {
                    "status": "failed",
                    "images": [{"b64_json": ONE_PIXEL_PNG}],
                }
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("ImageItemError", result.stderr)

    def test_nested_error_object_blocks_json_image(self) -> None:
        response_body = json.dumps(
            {
                "result": {
                    "error": {"message": "nested generation error"},
                    "images": [{"b64_json": ONE_PIXEL_PNG}],
                }
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("ImageItemError", result.stderr)

    def test_common_base64_alias_is_accepted(self) -> None:
        response_body = json.dumps(
            {"images": [{"image_base64": ONE_PIXEL_PNG}]}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_data_url_string_in_image_container_is_accepted(self) -> None:
        response_body = json.dumps(
            {"images": [f"data:image/png;base64,{ONE_PIXEL_PNG}"]}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_json_partial_response_is_not_forced_to_final(self) -> None:
        response_body = json.dumps(
            {
                "type": "image_generation.partial_image",
                "b64_json": ONE_PIXEL_PNG,
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "application/json") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)

    def test_generic_completed_suffix_is_classified_as_final(self) -> None:
        self.assertTrue(is_final_event(["vendor.job.completed"]))

    def test_not_done_event_is_not_classified_as_final(self) -> None:
        self.assertFalse(is_final_event(["vendor.job.not_done"]))
        event = {
            "type": "vendor.job.not_done",
            "b64_json": ONE_PIXEL_PNG,
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)

    def test_response_message_input_image_is_not_treated_as_generated_output(self) -> None:
        event = {
            "type": "response.completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{ONE_PIXEL_PNG}",
                        }
                    ],
                }
            ],
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)

    def test_partial_only_stream_does_not_promote_preview_to_final(self) -> None:
        event = {
            "type": "image_generation.partial_image",
            "b64_json": ONE_PIXEL_PNG,
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()
            partial_exists = (out_dir / "test-partial-0.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertTrue(partial_exists)
        self.assertIn("NoFinalImageSaved", result.stderr)

    def test_stream_error_does_not_promote_previous_image_to_final(self) -> None:
        partial_event = {
            "type": "vendor.preview",
            "b64_json": ONE_PIXEL_PNG,
        }
        error_event = {
            "type": "error",
            "error": {"message": "upstream generation failed"},
        }
        response_body = (
            f"data: {json.dumps(partial_event)}\n\n"
            f"data: {json.dumps(error_event)}\n\n"
            "data: [DONE]\n\n"
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("StreamError", result.stderr)
        self.assertIn("NoFinalImageSaved", result.stderr)

    def test_error_label_without_error_object_blocks_candidate_promotion(self) -> None:
        candidate_event = {
            "type": "vendor.image",
            "b64_json": ONE_PIXEL_PNG,
        }
        error_event = {
            "type": "error",
            "message": "upstream generation failed",
        }
        response_body = (
            f"data: {json.dumps(candidate_event)}\n\n"
            f"data: {json.dumps(error_event)}\n\n"
            "data: [DONE]\n\n"
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("StreamError", result.stderr)

    def test_invalid_sse_json_blocks_candidate_promotion(self) -> None:
        candidate_event = {
            "type": "vendor.image",
            "b64_json": ONE_PIXEL_PNG,
        }
        response_body = (
            f"data: {json.dumps(candidate_event)}\n\n"
            "data: {invalid-json\n\n"
            "data: [DONE]\n\n"
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("InvalidStreamEvent", result.stderr)

    def test_stream_error_redacts_api_key_from_logs_and_manifest(self) -> None:
        error_event = {
            "type": "error",
            "error": {"message": "upstream echoed test-key while failing"},
        }
        response_body = (
            f"data: {json.dumps(error_event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            manifest_text = (out_dir / "test-manifest.json").read_text(encoding="utf-8")

        self.assertEqual(result.returncode, 1)
        self.assertNotIn("test-key", result.stderr)
        self.assertNotIn("test-key", manifest_text)
        self.assertIn("[REDACTED]", result.stderr)

    def test_truncated_png_payload_is_rejected(self) -> None:
        event = {
            "type": "image_generation.completed",
            "b64_json": base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii"),
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("ImagePayloadError", result.stderr)

    def test_png_with_ihdr_but_without_iend_is_rejected(self) -> None:
        truncated_png = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR"
            b"\x00\x00\x00\x01\x00\x00\x00\x01"
        )
        event = {
            "type": "image_generation.completed",
            "b64_json": base64.b64encode(truncated_png).decode("ascii"),
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("ImagePayloadError", result.stderr)

    def test_png_with_invalid_chunks_is_not_reported_ready(self) -> None:
        ihdr_data = (
            b"\x00\x00\x00\x01"
            b"\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00"
        )
        invalid_png = (
            b"\x89PNG\r\n\x1a\n"
            + len(ihdr_data).to_bytes(4, "big")
            + b"IHDR"
            + ihdr_data
            + b"\x00\x00\x00\x00"
            + b"\x00\x00\x00\x00IEND\xaeB\x60\x82"
        )
        event = {
            "type": "image_generation.completed",
            "b64_json": base64.b64encode(invalid_png).decode("ascii"),
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("ImagePayloadError", result.stderr)

    def test_fake_jpeg_markers_are_not_reported_ready(self) -> None:
        invalid_jpeg = b"\xff\xd8\xff\xe0\x00\x02\xff\xd9"
        event = {
            "type": "image_generation.completed",
            "b64_json": base64.b64encode(invalid_jpeg).decode("ascii"),
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(
                    f"{server.base_url}/v1",
                    out_dir,
                    ["--output-format", "jpeg"],
                )
            final_exists = (out_dir / "test-final.jpg").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("ImagePayloadError", result.stderr)

    def test_empty_webp_chunk_is_not_reported_ready(self) -> None:
        invalid_webp = b"RIFF\x0c\x00\x00\x00WEBPVP8 \x00\x00\x00\x00"
        event = {
            "type": "image_generation.completed",
            "b64_json": base64.b64encode(invalid_webp).decode("ascii"),
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(
                    f"{server.base_url}/v1",
                    out_dir,
                    ["--output-format", "webp"],
                )
            final_exists = (out_dir / "test-final.webp").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("ImagePayloadError", result.stderr)

    def test_utf8_bom_before_first_sse_event_is_accepted(self) -> None:
        event = {"type": "image_generation.completed", "b64_json": ONE_PIXEL_PNG}
        response_body = (
            "\ufeff"
            f"data: {json.dumps(event)}\n\n"
            "data: [DONE]\n\n"
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(final_exists)

    def test_intermediate_image_is_not_promoted_to_final(self) -> None:
        event = {
            "type": "image_generation.intermediate",
            "b64_json": ONE_PIXEL_PNG,
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_exists = (out_dir / "test-final.png").exists()

        self.assertEqual(result.returncode, 1)
        self.assertFalse(final_exists)
        self.assertIn("NoFinalImageSaved", result.stderr)

    def test_unknown_image_event_promotes_candidate_after_clean_done(self) -> None:
        event = {
            "type": "vendor.image",
            "data": {"b64_json": ONE_PIXEL_PNG},
        }
        response_body = (
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(response_body, "text/event-stream") as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_bytes = (out_dir / "test-final.png").read_bytes() if result.returncode == 0 else b""

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)
        self.assertIn("promoted_final", result.stdout)

    def test_html_200_response_reports_protocol_error(self) -> None:
        case = _run_case(b"<html>not an SSE stream</html>", "text/html")
        errors = case.manifest["errors"]
        self.assertIsInstance(errors, list)
        assert isinstance(errors, list)

        self.assertEqual(case.process.returncode, 1)
        self.assertNotIn('"type": "response_started"', case.process.stdout)
        self.assertIn("UnexpectedContentType", case.process.stderr)
        self.assertIn("text/html", case.process.stderr)
        self.assertIsNone(case.manifest["response_mode"])
        self.assertEqual(errors[0]["error"], "UnexpectedContentType")

    def test_http_error_redacts_api_key_and_writes_manifest(self) -> None:
        response_body = json.dumps(
            {"error": {"message": "Authorization Bearer test-key is invalid"}}
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(
                response_body,
                "application/json",
                status_code=401,
            ) as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            manifest_path = out_dir / "test-manifest.json"
            manifest_exists = manifest_path.exists()
            manifest_text = manifest_path.read_text(encoding="utf-8") if manifest_exists else ""

        self.assertEqual(result.returncode, 1)
        self.assertTrue(manifest_exists)
        self.assertNotIn("test-key", result.stderr)
        self.assertNotIn("test-key", manifest_text)

    def test_http_error_preview_allows_exactly_one_mib(self) -> None:
        case = _run_case(
            b"x" * ERROR_PREVIEW_LIMIT,
            "text/plain",
            status_code=400,
        )
        errors = case.manifest["errors"]
        self.assertIsInstance(errors, list)
        assert isinstance(errors, list)
        self.assertEqual(len(errors), 1)
        error = errors[0]
        self.assertIsInstance(error, dict)
        assert isinstance(error, dict)

        self.assertIn("body_preview", error)
        self.assertEqual(len(error["body_preview"].encode("utf-8")), ERROR_PREVIEW_LIMIT)
        self.assertEqual(error["message"], "x" * 2000)
        self.assertFalse(error["body_truncated"])

    def test_http_error_preview_truncates_one_mib_plus_one_byte(self) -> None:
        case = _run_case(
            b"x" * (ERROR_PREVIEW_LIMIT + 1),
            "text/plain",
            status_code=400,
        )
        errors = case.manifest["errors"]
        self.assertIsInstance(errors, list)
        assert isinstance(errors, list)
        self.assertEqual(len(errors), 1)
        error = errors[0]
        self.assertIsInstance(error, dict)
        assert isinstance(error, dict)

        self.assertIn("body_preview", error)
        self.assertEqual(len(error["body_preview"].encode("utf-8")), ERROR_PREVIEW_LIMIT)
        self.assertEqual(error["message"], "x" * 2000)
        self.assertTrue(error["body_truncated"])

    def test_http_error_redacts_escaped_signed_url(self) -> None:
        signed_path = "escaped-path-secret"
        signed_query = "escaped-query-secret"
        response_body = (
            '{"error":{"message":"https:\\/\\/cdn.example.test\\/'
            f'{signed_path}\\/image.png?token={signed_query}"}}'
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(
                response_body,
                "application/json",
                status_code=401,
            ) as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            manifest_text = (out_dir / "test-manifest.json").read_text(encoding="utf-8")

        self.assertEqual(result.returncode, 1)
        self.assertNotIn(signed_path, result.stderr)
        self.assertNotIn(signed_path, manifest_text)
        self.assertNotIn(signed_query, result.stderr)
        self.assertNotIn(signed_query, manifest_text)

    def test_http_error_redacts_unicode_escaped_signed_url(self) -> None:
        signed_path = "unicode-path-secret"
        signed_query = "unicode-query-secret"
        escaped_scheme = "\\u0068\\u0074\\u0074\\u0070\\u0073"
        response_body = (
            '{"error":{"message":"'
            f'{escaped_scheme}\\u003a\\u002f\\u002fcdn.example.test'
            f'\\u002f{signed_path}\\u002fimage.png?token={signed_query}'
            '"}}'
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(
                response_body,
                "application/json",
                status_code=401,
            ) as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            manifest_text = (out_dir / "test-manifest.json").read_text(encoding="utf-8")

        self.assertEqual(result.returncode, 1)
        self.assertNotIn(signed_path, result.stderr)
        self.assertNotIn(signed_path, manifest_text)
        self.assertNotIn(signed_query, result.stderr)
        self.assertNotIn(signed_query, manifest_text)

    def test_saved_final_survives_abrupt_chunked_eof(self) -> None:
        event = {
            "type": "image_generation.completed",
            "b64_json": ONE_PIXEL_PNG,
        }
        body = f"data: {json.dumps(event)}\n\n".encode("utf-8")
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(
                body,
                "text/event-stream",
                abrupt_chunked=True,
            ) as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            final_bytes = (out_dir / "test-final.png").read_bytes()
            manifest = json.loads(
                (out_dir / "test-manifest.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)
        self.assertFalse(manifest["stream_done"])
        self.assertTrue(manifest["stream_tail_warning"])

    def test_cross_origin_redirect_strips_auth_and_resolves_relative_image(self) -> None:
        event = {
            "type": "image_generation.completed",
            "url": "generated.png",
        }
        body = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(body, "text/event-stream", image_body=ONE_PIXEL_PNG_BYTES) as target:
                location = f"{target.base_url}/new/v1/images/generations"
                with _Server(
                    b"",
                    None,
                    status_code=307,
                    response_headers={"Location": location},
                ) as source:
                    result = _run_script(f"{source.base_url}/old/v1", out_dir)
            manifest = json.loads(
                (out_dir / "test-manifest.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(target.post_authorizations, [None])
        self.assertEqual(target.get_paths, ["/new/v1/images/generated.png"])
        codes = {warning["code"] for warning in manifest["network_warnings"]}
        self.assertIn("cross_origin_redirect", codes)

    def test_http_private_image_and_remote_type_are_warned_and_redacted(self) -> None:
        event = {
            "type": "Authorization Bearer test-key",
            "status": "completed",
            "url": "/generated.png",
        }
        body = json.dumps(event).encode("utf-8")
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(
                body,
                "application/json",
                image_body=ONE_PIXEL_PNG_BYTES,
            ) as server:
                result = _run_script(f"{server.base_url}/v1", out_dir)
            manifest_text = (out_dir / "test-manifest.json").read_text(encoding="utf-8")
            manifest = json.loads(manifest_text)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("test-key", result.stdout)
        self.assertNotIn("test-key", result.stderr)
        self.assertNotIn("test-key", manifest_text)
        codes = {warning["code"] for warning in manifest["network_warnings"]}
        self.assertIn("insecure_http", codes)
        self.assertIn("private_image_host", codes)

    def test_image_count_budget_stops_after_32_records(self) -> None:
        event = {
            "type": "image_generation.completed",
            "data": [{"b64_json": ONE_PIXEL_PNG} for _ in range(33)],
        }
        case = _run_case(
            f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8"),
            "text/event-stream",
        )

        self.assertEqual(len(case.manifest["saved"]), 32)
        self.assertTrue(
            any(error["error"] == "ResourceLimitError" for error in case.manifest["errors"])
        )

    def test_same_second_default_basename_is_reserved_without_collision(self) -> None:
        now = datetime(2026, 7, 12, 0, 0, 0, tzinfo=timezone.utc)
        preferred = stream_image.make_default_basename("雨夜档案馆", now=now)

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            first = stream_image.reserve_output_basename(
                out_dir,
                preferred,
                now=now,
                token="runid123",
            )
            second = stream_image.reserve_output_basename(
                out_dir,
                preferred,
                now=now,
                token="runid123",
            )

        self.assertEqual(first, preferred)
        self.assertRegex(
            second,
            rf"^{preferred}-20260712T000000000000Z-runid123(?:-[0-9]+)?$",
        )
        self.assertNotEqual(first, second)

    def test_existing_final_without_manifest_forces_unique_basename(self) -> None:
        now = datetime(2026, 7, 12, 0, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            existing = out_dir / "shot-final.png"
            existing.write_bytes(b"existing-image")

            reserved = stream_image.reserve_output_basename(
                out_dir,
                "shot",
                now=now,
                token="runid123",
            )
            existing_bytes = existing.read_bytes()

        self.assertNotEqual(reserved, "shot")
        self.assertEqual(existing_bytes, b"existing-image")

    def test_concurrent_output_reservations_are_unique(self) -> None:
        now = datetime(2026, 7, 12, 0, 0, 0, tzinfo=timezone.utc)
        barrier = threading.Barrier(4)
        results: queue.Queue[str | BaseException] = queue.Queue()

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)

            def reserve() -> None:
                try:
                    barrier.wait(timeout=5)
                    results.put(
                        stream_image.reserve_output_basename(
                            out_dir,
                            "concurrent",
                            now=now,
                            token="runid123",
                        )
                    )
                except BaseException as exc:
                    results.put(exc)

            threads = [threading.Thread(target=reserve) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5)

            reserved = [results.get_nowait() for _ in range(4)]

        failures = [value for value in reserved if isinstance(value, BaseException)]
        self.assertEqual(failures, [])
        names = [value for value in reserved if isinstance(value, str)]
        self.assertEqual(len(set(names)), 4)
        self.assertIn("concurrent", names)

    def test_repeated_multi_image_runs_keep_separate_output_groups(self) -> None:
        multi_event = {
            "type": "image_generation.completed",
            "data": [
                {"b64_json": ONE_PIXEL_PNG},
                {"b64_json": ONE_PIXEL_PNG},
            ],
        }
        single_event = {
            "type": "image_generation.completed",
            "b64_json": ONE_PIXEL_PNG,
        }
        multi_body = (
            f"data: {json.dumps(multi_event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )
        single_body = (
            f"data: {json.dumps(single_event)}\n\ndata: [DONE]\n\n".encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(multi_body, "text/event-stream") as first_server:
                first = _run_script(f"{first_server.base_url}/v1", out_dir)
            with _Server(single_body, "text/event-stream") as second_server:
                second = _run_script(f"{second_server.base_url}/v1", out_dir)

            final_names = sorted(path.name for path in out_dir.glob("*-final*.png"))
            manifest_names = sorted(path.name for path in out_dir.glob("*-manifest.json"))
            second_ready = next(
                json.loads(line)
                for line in second.stdout.splitlines()
                if '"type": "final_ready"' in line
            )

        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(len(final_names), 3)
        self.assertIn("test-final.png", final_names)
        self.assertIn("test-final-2.png", final_names)
        self.assertEqual(len(manifest_names), 2)
        self.assertNotEqual(Path(second_ready["path"]).name, "test-final.png")

    def test_overwrite_flag_reuses_exact_basename(self) -> None:
        event = {
            "type": "image_generation.completed",
            "b64_json": ONE_PIXEL_PNG,
        }
        body = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode("utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            with _Server(body, "text/event-stream") as server:
                first = _run_script(f"{server.base_url}/v1", out_dir)
                (out_dir / "test-final.png").write_bytes(b"replace-me")
                second = _run_script(
                    f"{server.base_url}/v1",
                    out_dir,
                    ["--overwrite"],
                )
            final_bytes = (out_dir / "test-final.png").read_bytes()
            manifest_names = sorted(path.name for path in out_dir.glob("*-manifest.json"))

        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(final_bytes, ONE_PIXEL_PNG_BYTES)
        self.assertEqual(manifest_names, ["test-manifest.json"])

    def test_read_timeout_default_is_ten_minutes(self) -> None:
        with mock.patch.object(
            sys,
            "argv",
            ["stream_image.py", "--prompt", "x", "--dry-run"],
        ):
            args = stream_image.parse_args()

        self.assertEqual(args.read_timeout, 600.0)

    def test_pillow_open_is_restricted_to_target_formats(self) -> None:
        with mock.patch("PIL.Image.open", side_effect=OSError("invalid")) as image_open:
            with self.assertRaises(ValueError):
                stream_image.verify_decodable_image(b"not-an-image")

        self.assertEqual(
            image_open.call_args.kwargs.get("formats"),
            ("PNG", "JPEG", "WEBP"),
        )
        self.assertEqual(stream_image.MAX_IMAGE_PIXELS, 40_000_000)

    def test_non_ascii_prompt_gets_unique_default_basename(self) -> None:
        now = datetime(2026, 7, 12, 0, 0, 0, tzinfo=timezone.utc)
        first = stream_image.make_default_basename("雨夜档案馆", now=now)
        second = stream_image.make_default_basename(
            "雨夜档案馆",
            now=now + timedelta(seconds=1),
        )

        self.assertRegex(first, r"^image-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
