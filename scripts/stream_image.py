#!/usr/bin/env python3
"""Stream image generation over raw SSE and save partial/final images."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import io
import ipaddress
import json
import os
import re
import secrets
import socket
import sys
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

DEFAULT_BASE_URL = "https://image.model-go.com/v1"
FINAL_EVENT_TYPES = {
    "image.generation.result",
    "image.generation.completed",
    "image.generation.done",
    "image.generation.succeeded",
    "image_generation.result",
    "image_generation.completed",
    "image_generation.done",
    "image_generation.succeeded",
    "response.completed",
}
IMAGE_CONTAINER_KEYS = (
    "data",
    "output",
    "outputs",
    "result",
    "results",
    "response",
    "images",
    "image",
    "artifacts",
    "generations",
)
IMAGE_BASE64_KEYS = ("b64_json", "base64", "image_base64")
IMAGE_URL_KEYS = ("url", "image_url", "download_url")
PARTIAL_EVENT_TOKENS = {"partial", "chunk", "preview", "progress", "intermediate", "delta"}
NEGATIVE_FINAL_TOKENS = {
    "not",
    "incomplete",
    "failed",
    "error",
    "invalid",
    "rejected",
    "denied",
    "expired",
    "timeout",
    "cancelled",
    "canceled",
    "aborted",
}
TRANSIENT_EVENT_TOKENS = {"queued", "pending", "starting", "started", "processing", "running"}
FINAL_EVENT_TOKENS = {
    "completed",
    "complete",
    "result",
    "final",
    "done",
    "success",
    "succeeded",
}
FINAL_CANDIDATE_TOKENS = {"image", "generation", "output", "artifact"}
NON_IMAGE_NODE_TOKENS = {"message", "input", "text", "tool", "audio"}
MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_SAVED_IMAGES = 32
MAX_TOTAL_IMAGE_BYTES = 256 * 1024 * 1024
MAX_CONTAINER_DEPTH = 6
MAX_RESPONSE_BYTES = 256 * 1024 * 1024
MAX_SSE_EVENT_BYTES = 96 * 1024 * 1024
MAX_ERROR_PREVIEW_BYTES = 1024 * 1024
MAX_REDIRECTS = 5
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    return value[:60] or "image"


def make_default_basename(prompt: str, now: datetime | None = None) -> str:
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    timestamp = current.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
    return f"{slugify(prompt)[:40]}-{timestamp}-{digest}"


def read_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        return Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if args.prompt:
        return args.prompt.strip()
    raise SystemExit("Provide --prompt or --prompt-file.")


def resolve_base_url() -> str:
    return os.environ.get("GENIMG2_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL


def build_images_url(base_url: str) -> str:
    parsed = urlsplit(base_url.strip())
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
    ):
        raise SystemExit("GENIMG2_BASE_URL must be an absolute HTTP or HTTPS URL.")
    path = parsed.path.rstrip("/")
    if path.endswith("/images/generations"):
        endpoint_path = path
    else:
        endpoint_path = (path or "/v1") + "/images/generations"
    return urlunsplit((parsed.scheme, parsed.netloc, endpoint_path, parsed.query, ""))


def validate_basename(value: str) -> str:
    if value in {"", ".", ".."} or Path(value).name != value or "/" in value or "\\" in value:
        raise SystemExit("--basename must be a single filename component without path separators.")
    return value


def _has_existing_output_artifacts(
    out_dir: Path,
    basename: str,
    reservation_path: Path,
) -> bool:
    final_exact_prefix = f"{basename}-final."
    final_numbered_prefix = f"{basename}-final-"
    partial_prefix = f"{basename}-partial-"
    return any(
        path != reservation_path
        and (
            path.name.startswith(final_exact_prefix)
            or path.name.startswith(final_numbered_prefix)
            or path.name.startswith(partial_prefix)
        )
        for path in out_dir.iterdir()
    )


def reserve_output_basename(
    out_dir: Path,
    preferred: str,
    *,
    overwrite: bool = False,
    now: datetime | None = None,
    token: str | None = None,
) -> str:
    preferred = validate_basename(preferred)
    out_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        return preferred

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    timestamp = current.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_token = token or secrets.token_hex(4)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_token):
        raise ValueError("Output reservation token contains unsupported characters.")
    unique_stem = f"{preferred}-{timestamp}-{run_token}"

    attempt = 0
    while True:
        if attempt == 0:
            candidate = preferred
        elif attempt == 1:
            candidate = unique_stem
        else:
            candidate = f"{unique_stem}-{attempt}"
        reservation_path = out_dir / f"{candidate}-manifest.json"
        reservation = {
            "mode": "reservation",
            "created_at": current.astimezone(timezone.utc).isoformat(),
            "basename": candidate,
        }
        try:
            descriptor = os.open(
                reservation_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError:
            attempt += 1
            continue

        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as reservation_file:
                json.dump(reservation, reservation_file, ensure_ascii=False)
                reservation_file.write("\n")
        except BaseException:
            reservation_path.unlink(missing_ok=True)
            raise

        if _has_existing_output_artifacts(out_dir, candidate, reservation_path):
            reservation_path.unlink(missing_ok=True)
            attempt += 1
            continue
        return candidate


def resolve_api_key() -> tuple[str | None, str | None]:
    if os.environ.get("IMAGE_MODEL_GO_API_KEY"):
        return os.environ["IMAGE_MODEL_GO_API_KEY"], "IMAGE_MODEL_GO_API_KEY"
    if os.environ.get("GENIMG2_API_KEY"):
        return os.environ["GENIMG2_API_KEY"], "GENIMG2_API_KEY"
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"], "OPENAI_API_KEY"
    return None, None


def positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream image generation and save partial/final outputs.")
    parser.add_argument("--prompt", help="Image prompt text.")
    parser.add_argument("--prompt-file", help="Path to a UTF-8 text file containing the prompt.")
    parser.add_argument("--out-dir", default="output/genimg2", help="Directory for generated files.")
    parser.add_argument("--basename", help="Base filename without extension.")
    parser.add_argument("--model", default="gpt-image-2", help="Image model, default: gpt-image-2.")
    parser.add_argument("--n", type=int, default=1, help="Number of images to request, default: 1.")
    parser.add_argument("--size", default="1024x1024", help="Image size or auto.")
    parser.add_argument(
        "--quality",
        default="low",
        choices=["low", "medium", "high", "auto"],
        help="Generation quality.",
    )
    parser.add_argument(
        "--partial-images",
        type=int,
        default=2,
        choices=range(0, 4),
        metavar="0-3",
        help="Number of partial previews to request.",
    )
    parser.add_argument(
        "--output-format",
        default="png",
        choices=["png", "jpeg", "webp"],
        help="Output image format.",
    )
    parser.add_argument(
        "--background",
        default="auto",
        choices=["auto", "opaque", "transparent"],
        help="Background mode. Do not use transparent with gpt-image-2.",
    )
    parser.add_argument(
        "--moderation",
        default="auto",
        choices=["auto", "low"],
        help="Moderation strictness for supported GPT Image models.",
    )
    parser.add_argument(
        "--output-compression",
        type=int,
        choices=range(0, 101),
        metavar="0-100",
        help="Compression for jpeg/webp outputs.",
    )
    parser.add_argument(
        "--read-timeout",
        type=positive_float,
        default=600.0,
        help="Maximum seconds to wait between response bytes, default: 600.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow an existing basename's image and manifest files to be replaced.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned payload and paths only.")
    return parser.parse_args()


def build_payload(args: argparse.Namespace, prompt: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "prompt": prompt,
        "n": args.n,
        "stream": True,
        "partial_images": args.partial_images,
    }
    if args.size != "auto":
        payload["size"] = args.size
    if args.quality != "auto":
        payload["quality"] = args.quality
    if args.output_format != "png":
        payload["output_format"] = args.output_format
    if args.background != "auto":
        payload["background"] = args.background
    if args.moderation != "auto":
        payload["moderation"] = args.moderation
    if args.output_compression is not None:
        payload["output_compression"] = args.output_compression
    return payload


class ResponseLimitError(ValueError):
    pass


class ResourceLimitError(ValueError):
    pass


@dataclass
class RunBudget:
    image_count: int = 0
    image_bytes: int = 0

    def reserve(self, size: int) -> None:
        if self.image_count >= MAX_SAVED_IMAGES:
            raise ResourceLimitError("Run exceeds the 32-image save limit.")
        if self.image_bytes + size > MAX_TOTAL_IMAGE_BYTES:
            raise ResourceLimitError("Run exceeds the 256 MiB image output limit.")
        self.image_count += 1
        self.image_bytes += size


@dataclass(frozen=True)
class SSERecord:
    event_name: str | None
    data: str
    framed: bool


@dataclass
class _SSEParseState:
    saw_sse_field: bool = False


def iter_limited_response_lines(
    response: httpx.Response,
    total_limit: int,
):
    total = 0
    pending = bytearray()
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > total_limit:
            raise ResponseLimitError("Response exceeds the 256 MiB limit.")
        pending.extend(chunk)
        while (newline := pending.find(b"\n")) >= 0:
            raw = bytes(pending[:newline])
            del pending[: newline + 1]
            if raw.endswith(b"\r"):
                raw = raw[:-1]
            yield raw.decode("utf-8")
    if pending:
        yield bytes(pending).decode("utf-8")


def _iter_limited_sse_input_lines(lines, total_limit: int):
    total = 0
    saw_line = False
    for line in lines:
        if line is not None:
            total += len(line.encode("utf-8")) + (1 if saw_line else 0)
            if total > total_limit:
                raise ResponseLimitError("Response exceeds the 256 MiB limit.")
            saw_line = True
        yield line


def iter_sse_records(
    lines,
    event_limit: int = MAX_SSE_EVENT_BYTES,
    state: _SSEParseState | None = None,
):
    parse_state = state if state is not None else _SSEParseState()
    data_lines: list[str] = []
    data_size = 0
    raw_lines: list[str] = []
    event_name: str | None = None
    first_line = True
    for line in lines:
        if line is None:
            continue
        if first_line:
            line = line.removeprefix("\ufeff")
            first_line = False
        if line == "":
            if data_lines:
                yield SSERecord(event_name, "\n".join(data_lines), True)
                data_lines = []
                data_size = 0
                event_name = None
            continue
        if line.startswith("event:"):
            parse_state.saw_sse_field = True
            event_name = line[6:].lstrip()
        elif line.startswith("data:"):
            parse_state.saw_sse_field = True
            data = line[5:]
            if data.startswith(" "):
                data = data[1:]
            data_size += len(data.encode("utf-8")) + (1 if data_lines else 0)
            if data_size > event_limit:
                raise ResponseLimitError("SSE event exceeds the 96 MiB limit.")
            data_lines.append(data)
        elif line.startswith(("id:", "retry:", ":")):
            parse_state.saw_sse_field = True
        elif not parse_state.saw_sse_field and not line.startswith(":"):
            raw_lines.append(line)
    if data_lines:
        yield SSERecord(event_name, "\n".join(data_lines), True)
    elif raw_lines and not parse_state.saw_sse_field:
        yield SSERecord(None, "\n".join(raw_lines), False)


def iter_sse_lines(
    lines,
    total_limit: int = MAX_RESPONSE_BYTES,
    event_limit: int = MAX_SSE_EVENT_BYTES,
):
    for record in iter_sse_records(
        _iter_limited_sse_input_lines(lines, total_limit),
        event_limit=event_limit,
    ):
        yield record.event_name, record.data


def iter_sse_events(response: httpx.Response):
    for record in iter_sse_records(
        iter_limited_response_lines(response, MAX_RESPONSE_BYTES)
    ):
        yield record.event_name, record.data


def sniff_response_mode(text: str) -> str | None:
    stripped = text.lstrip("\ufeff \t\r\n")
    if stripped.startswith(("{", "[")):
        return "json"
    first_line = stripped.splitlines()[0] if stripped else ""
    if first_line.startswith(("data:", "event:", "id:", "retry:", ":")):
        return "sse"
    return None


def is_non_output_node(event_types: list[str]) -> bool:
    for event_type in event_types:
        tokens = set(event_tokens(event_type))
        if tokens & {"input", "message"}:
            return True
        if tokens & FINAL_CANDIDATE_TOKENS:
            continue
        if tokens & NON_IMAGE_NODE_TOKENS:
            return True
    return False


@dataclass(frozen=True)
class ExtractedImage:
    b64_json: str | None
    url: str | None
    revised_prompt: str | None
    direct_types: tuple[str, ...]
    inherited_types: tuple[str, ...]


def extract_items(event_obj: dict[str, Any]) -> tuple[list[ExtractedImage], list[str]]:
    root_prompt = event_obj.get("revised_prompt")

    def normalize(
        value: Any,
        direct_types: tuple[str, ...],
        inherited_types: tuple[str, ...],
    ) -> ExtractedImage | None:
        if isinstance(value, str) and value.strip():
            scalar = value.strip()
            if scalar[:5].lower() == "data:" or scalar.lower().startswith(("http://", "https://")):
                return ExtractedImage(
                    b64_json=None,
                    url=scalar,
                    revised_prompt=root_prompt if isinstance(root_prompt, str) else None,
                    direct_types=direct_types,
                    inherited_types=inherited_types,
                )
            return ExtractedImage(
                b64_json=scalar,
                url=None,
                revised_prompt=root_prompt if isinstance(root_prompt, str) else None,
                direct_types=direct_types,
                inherited_types=inherited_types,
            )
        if not isinstance(value, dict):
            return None
        b64_json = next(
            (
                value[key]
                for key in IMAGE_BASE64_KEYS
                if isinstance(value.get(key), str) and value[key].strip()
            ),
            None,
        )
        url = next(
            (
                value[key]
                for key in IMAGE_URL_KEYS
                if isinstance(value.get(key), str) and value[key].strip()
            ),
            None,
        )
        if not b64_json and not url:
            return None
        revised_prompt = value.get("revised_prompt") or root_prompt
        return ExtractedImage(
            b64_json=b64_json,
            url=url,
            revised_prompt=revised_prompt if isinstance(revised_prompt, str) else None,
            direct_types=direct_types,
            inherited_types=inherited_types,
        )

    items: list[ExtractedImage] = []
    item_errors: list[str] = []

    def collect(
        value: Any,
        depth: int,
        inherited_types: tuple[str, ...] = (),
        ancestor_signatures: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        if depth > MAX_CONTAINER_DEPTH:
            return
        if isinstance(value, list):
            for child in value:
                collect(child, depth + 1, inherited_types, ancestor_signatures)
            return
        if not isinstance(value, dict):
            item = normalize(value, (), inherited_types)
            if item and (item.b64_json, item.url) not in ancestor_signatures:
                items.append(item)
            return
        node_types = tuple(get_direct_event_types(value))
        if is_non_output_node(node_types):
            return
        error_value = value.get("error")
        if error_value or is_terminal_error_event(node_types):
            if isinstance(error_value, dict):
                message = error_value.get("message") or json.dumps(error_value, ensure_ascii=False)
            elif error_value:
                message = str(error_value)
            else:
                message = value.get("message") or "Image item reported a terminal error."
            item_errors.append(str(message))
            return

        branch_signatures = set(ancestor_signatures)
        item = normalize(value, node_types, inherited_types)
        if item and (item.b64_json, item.url) not in branch_signatures:
            items.append(item)
            branch_signatures.add((item.b64_json, item.url))

        combined_types = list(inherited_types)
        for node_type in node_types:
            if node_type not in combined_types:
                combined_types.append(node_type)
        for key in IMAGE_CONTAINER_KEYS:
            if key in value:
                collect(
                    value[key],
                    depth + 1,
                    tuple(combined_types),
                    frozenset(branch_signatures),
                )

    collect(event_obj, 0)
    return items, item_errors


def get_direct_event_types(event_obj: dict[str, Any]) -> list[str]:
    event_types: list[str] = []
    for key in ("object", "type", "event", "status", "state", "sse_event"):
        value = event_obj.get(key)
        if isinstance(value, str) and value and value not in event_types:
            event_types.append(value)
    return event_types


def get_event_types(event_obj: dict[str, Any]) -> list[str]:
    return get_direct_event_types(event_obj)


def find_error_value(event_obj: dict[str, Any]) -> Any:
    error_value = event_obj.get("error")
    return error_value if error_value else None


def event_tokens(event_type: str) -> list[str]:
    return list(filter(None, re.split(r"[._-]+", event_type.lower())))


def is_partial_event(event_types: list[str]) -> bool:
    return any(set(event_tokens(event_type)) & PARTIAL_EVENT_TOKENS for event_type in event_types)


def is_terminal_error_event(event_types: list[str]) -> bool:
    return any(set(event_tokens(event_type)) & NEGATIVE_FINAL_TOKENS for event_type in event_types)


def is_transient_event(event_types: list[str]) -> bool:
    return any(set(event_tokens(event_type)) & TRANSIENT_EVENT_TOKENS for event_type in event_types)


def is_final_event(event_types: list[str]) -> bool:
    for event_type in event_types:
        lowered = event_type.lower()
        tokens = event_tokens(lowered)
        if lowered in FINAL_EVENT_TYPES:
            return True
        if tokens and tokens[-1] in FINAL_EVENT_TOKENS and not (set(tokens) & NEGATIVE_FINAL_TOKENS):
            return True
    return False


def is_final_candidate(event_types: list[str]) -> bool:
    if not event_types:
        return True
    if is_partial_event(event_types) or is_terminal_error_event(event_types) or is_transient_event(event_types):
        return False
    for event_type in event_types:
        tokens = event_tokens(event_type)
        token_set = set(tokens)
        if token_set & NEGATIVE_FINAL_TOKENS:
            continue
        if token_set & FINAL_CANDIDATE_TOKENS:
            return True
        if tokens and tokens[-1] in FINAL_EVENT_TOKENS:
            return True
    return False


def classify_image_item(
    item: ExtractedImage,
    event_types: list[str],
    default_final: bool,
) -> str:
    direct_final = is_final_event(list(item.direct_types))
    direct_preview = is_partial_event(list(item.direct_types)) or is_transient_event(
        list(item.direct_types)
    )
    inherited_final = is_final_event(list(item.inherited_types)) or is_final_event(event_types)
    event_preview = is_partial_event(event_types) or is_transient_event(event_types)
    if direct_final:
        return "final"
    if direct_preview:
        return "partial"
    if inherited_final or (default_final and not event_preview):
        return "final"
    if event_preview:
        return "partial"
    return (
        "candidate"
        if is_final_candidate(list(item.direct_types + item.inherited_types) or event_types)
        else "partial"
    )


def atomic_write_bytes(path: Path, data: bytes) -> None:
    descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as temp_file:
            temp_file.write(data)
            temp_file.flush()
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def redact_text(value: Any, secrets: tuple[str | None, ...] = ()) -> str:
    text = str(value)
    text = re.sub(
        r"\\u([0-9A-Fa-f]{4})",
        lambda match: (
            chr(codepoint)
            if 0x20 <= (codepoint := int(match.group(1), 16)) <= 0x7E
            else match.group(0)
        ),
        text,
    )
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    text = re.sub(r"(?i)Bearer\s+[^\s\"']+", "Bearer [REDACTED]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", text)
    text = text.replace("\\/", "/")
    text = re.sub(
        r"https?://[^\s\"'<>]+",
        lambda match: sanitize_url(match.group(0)) or "[REDACTED_URL]",
        text,
        flags=re.IGNORECASE,
    )
    return text


def redact_structure(value: Any, secrets: tuple[str | None, ...] = ()) -> Any:
    if isinstance(value, str):
        return redact_text(value, secrets)
    if isinstance(value, dict):
        return {
            redact_text(key, secrets) if isinstance(key, str) else key: redact_structure(
                item, secrets
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_structure(item, secrets) for item in value]
    return value


def emit_json(
    value: Any,
    *,
    secrets: tuple[str | None, ...] = (),
    file=None,
    indent: int | None = None,
    flush: bool = True,
) -> None:
    print(
        json.dumps(
            redact_structure(value, secrets),
            indent=indent,
            ensure_ascii=False,
        ),
        file=file or sys.stdout,
        flush=flush,
    )


def sanitize_url(value: Any, preserve_path: bool = False) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    if value[:5].lower() == "data:":
        media_type = value[5:].split(";", 1)[0].split(",", 1)[0]
        return f"data:{media_type};[REDACTED]"
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
    except ValueError:
        return None
    if not parsed.scheme or not hostname:
        return None
    host = hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = f":{parsed.port}" if parsed.port else ""
    except ValueError:
        port = ""
    path = parsed.path
    if not preserve_path and path not in {"", "/"}:
        path = "/[REDACTED_PATH]"
    return urlunsplit((parsed.scheme, f"{host}{port}", path, "", ""))


def url_origin(value: str) -> tuple[str, str, int | None]:
    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80 if scheme == "http" else None
    return scheme, hostname, port


def host_is_non_global(hostname: str) -> bool:
    normalized = hostname.rstrip(".").lower()
    if normalized == "localhost" or normalized.endswith(".localhost"):
        return True
    try:
        return not ipaddress.ip_address(normalized.split("%", 1)[0]).is_global
    except ValueError:
        pass

    try:
        addresses = socket.getaddrinfo(normalized, None, type=socket.SOCK_STREAM)
    except OSError:
        return False
    for address in addresses:
        try:
            if not ipaddress.ip_address(address[4][0].split("%", 1)[0]).is_global:
                return True
        except ValueError:
            continue
    return False


def validate_remote_url(value: str, label: str) -> None:
    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError as exc:
        raise httpx.InvalidURL(f"{label} is invalid.") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
    ):
        raise httpx.InvalidURL(f"{label} must be a credential-free HTTP or HTTPS URL.")


@contextmanager
def stream_with_redirects(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    warning_callback: Callable[[str, str, str], None],
) -> Iterator[httpx.Response]:
    current_url = url
    method = "POST"
    current_headers = dict(headers)
    response: httpx.Response | None = None

    try:
        for redirect_count in range(MAX_REDIRECTS + 1):
            request_kwargs: dict[str, Any] = {"headers": current_headers}
            if method == "POST":
                request_kwargs["json"] = payload
            request = client.build_request(method, current_url, **request_kwargs)
            response = client.send(request, stream=True)
            if response.status_code not in REDIRECT_STATUS_CODES:
                yield response
                return

            if redirect_count == MAX_REDIRECTS:
                raise httpx.TooManyRedirects(
                    "Generation endpoint exceeded the five-redirect limit.",
                    request=request,
                )
            location = response.headers.get("location")
            if not location:
                raise httpx.HTTPStatusError(
                    "Generation endpoint returned a redirect without Location.",
                    request=request,
                    response=response,
                )
            next_url = urljoin(current_url, location)
            validate_remote_url(next_url, "Redirect target")

            if url_origin(current_url) != url_origin(next_url):
                current_headers = {
                    key: value
                    for key, value in current_headers.items()
                    if key.lower() != "authorization"
                }
                warning_callback(
                    "cross_origin_redirect",
                    "Authorization was removed before following a cross-origin redirect.",
                    next_url,
                )
            if urlsplit(next_url).scheme.lower() == "http":
                warning_callback(
                    "insecure_http",
                    "The generation endpoint uses unencrypted HTTP.",
                    next_url,
                )

            if response.status_code in {301, 302, 303} and method != "HEAD":
                method = "GET"
                current_headers = {
                    key: value
                    for key, value in current_headers.items()
                    if key.lower() != "content-type"
                }
            response.close()
            response = None
            current_url = next_url
    finally:
        if response is not None:
            response.close()


def media_type_image_format(media_type: str) -> str | None:
    normalized = media_type.lower().split(";", 1)[0].strip()
    return {
        "image/png": "png",
        "image/jpeg": "jpeg",
        "image/jpg": "jpeg",
        "image/webp": "webp",
    }.get(normalized)


def decode_base64_image(value: str) -> tuple[bytes, str | None]:
    encoded = value.strip()
    declared_format = None
    if encoded[:5].lower() == "data:":
        header, separator, encoded = encoded.partition(",")
        if not separator or ";base64" not in header.lower():
            raise ValueError("Unsupported image data URL.")
        declared_format = media_type_image_format(header[5:].split(";", 1)[0])
        if not declared_format:
            raise ValueError("Data URL must declare PNG, JPEG, or WebP.")
    encoded = "".join(encoded.split())
    max_encoded_length = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
    if len(encoded) > max_encoded_length:
        raise ValueError("Base64 image exceeds the 64 MiB limit.")
    if len(encoded) % 4 == 1:
        raise ValueError("Invalid base64 image payload.")
    encoded += "=" * (-len(encoded) % 4)
    try:
        data = base64.b64decode(encoded, altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image payload.") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Base64 image exceeds the 64 MiB limit.")
    return data, declared_format


def verify_decodable_image(data: bytes) -> str:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError(
            "Pillow is required to verify generated PNG, JPEG, and WebP images."
        ) from exc

    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
                image_format = {
                    "PNG": "png",
                    "JPEG": "jpeg",
                    "WEBP": "webp",
                }.get((image.format or "").upper())
                if not image_format:
                    raise ValueError("Payload is not a PNG, JPEG, or WebP image.")
                width, height = image.size
                if not width or not height or width * height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image dimensions exceed the 40 megapixel limit.")
                image.verify()
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
                image.load()
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Payload is not a complete, decodable PNG, JPEG, or WebP image.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels
    return image_format


def validate_image_bytes(
    data: bytes,
    declared_format: str | None = None,
    expected_format: str | None = None,
    enforce_declared_format: bool = True,
) -> str:
    image_format = verify_decodable_image(data)
    if enforce_declared_format and declared_format and declared_format != image_format:
        raise ValueError(
            f"Declared image format {declared_format} does not match {image_format} bytes."
        )
    normalized_expected = "jpeg" if expected_format == "jpg" else expected_format
    if normalized_expected and normalized_expected != image_format:
        raise ValueError(
            f"Requested image format {normalized_expected} but received {image_format}."
        )
    return image_format


def download_image_bytes(
    image_url: str,
    expected_format: str,
    warning_callback: Callable[[str, str, str], None] | None = None,
) -> tuple[bytes, str]:
    current_url = image_url
    timeout = httpx.Timeout(connect=30.0, read=60.0, write=30.0, pool=30.0)
    with httpx.Client(timeout=timeout, follow_redirects=False) as download_client:
        for _ in range(6):
            parsed_url = urlsplit(current_url)
            if (
                parsed_url.scheme not in {"http", "https"}
                or not parsed_url.netloc
                or parsed_url.username
                or parsed_url.password
            ):
                raise ValueError("Image URL must be credential-free HTTP or HTTPS.")
            if warning_callback is not None:
                if parsed_url.scheme == "http":
                    warning_callback(
                        "insecure_http",
                        "An image download uses unencrypted HTTP.",
                        current_url,
                    )
                if parsed_url.hostname and host_is_non_global(parsed_url.hostname):
                    warning_callback(
                        "private_image_host",
                        "An image download resolves to a non-global network address.",
                        current_url,
                    )

            with download_client.stream(
                "GET",
                current_url,
                headers={"Accept": "image/*"},
            ) as download:
                if download.status_code in {301, 302, 303, 307, 308}:
                    location = download.headers.get("location")
                    if not location:
                        raise ValueError(
                            f"Image host {parsed_url.netloc} returned a redirect without Location."
                        )
                    current_url = urljoin(current_url, location)
                    continue
                if download.status_code >= 400:
                    raise ValueError(
                        f"Image host {parsed_url.netloc} returned HTTP {download.status_code}."
                    )

                content_type = download.headers.get("content-type", "").split(";", 1)[0].lower()
                declared_format = media_type_image_format(content_type)
                content_length = download.headers.get("content-length")
                if content_length:
                    try:
                        declared_length = int(content_length)
                    except ValueError as exc:
                        raise ValueError("Image host returned an invalid Content-Length header.") from exc
                    if declared_length > MAX_IMAGE_BYTES:
                        raise ValueError("Downloaded image exceeds the 64 MiB limit.")

                content = bytearray()
                byte_count = 0
                for chunk in download.iter_bytes():
                    byte_count += len(chunk)
                    if byte_count > MAX_IMAGE_BYTES:
                        raise ValueError("Downloaded image exceeds the 64 MiB limit.")
                    content.extend(chunk)
                data = bytes(content)
                image_format = validate_image_bytes(
                    data,
                    declared_format,
                    expected_format,
                    enforce_declared_format=False,
                )
                return data, image_format
    raise ValueError("Image URL exceeded the redirect limit.")


def load_image_bytes(
    item: dict[str, Any],
    expected_format: str,
    warning_callback: Callable[[str, str, str], None] | None = None,
) -> tuple[bytes, str, str]:
    errors: list[str] = []
    b64_json = item.get("b64_json")
    if isinstance(b64_json, str) and b64_json:
        try:
            data, declared_format = decode_base64_image(b64_json)
            image_format = validate_image_bytes(data, declared_format, expected_format)
            return data, "base64", image_format
        except ValueError as exc:
            errors.append(str(exc))

    image_url = item.get("url")
    if isinstance(image_url, str) and image_url:
        if image_url[:5].lower() == "data:":
            try:
                data, declared_format = decode_base64_image(image_url)
                image_format = validate_image_bytes(data, declared_format, expected_format)
                return data, "data_url", image_format
            except ValueError as exc:
                errors.append(str(exc))
        else:
            try:
                data, image_format = download_image_bytes(
                    image_url,
                    expected_format,
                    warning_callback,
                )
                return data, "url", image_format
            except (ValueError, httpx.HTTPError, httpx.InvalidURL) as exc:
                if isinstance(exc, httpx.HTTPError):
                    errors.append(f"Image download failed: {type(exc).__name__}.")
                else:
                    errors.append(str(exc))

    raise ValueError("; ".join(errors) or "Image item has no usable base64 or URL payload.")


def write_image_item(
    item: dict[str, Any],
    path: Path,
    expected_format: str,
    budget: RunBudget | None = None,
    warning_callback: Callable[[str, str, str], None] | None = None,
) -> tuple[str, str]:
    data, source, image_format = load_image_bytes(
        item,
        expected_format,
        warning_callback,
    )
    if budget is not None:
        budget.reserve(len(data))
    atomic_write_bytes(path, data)
    return source, image_format


def main() -> int:
    args = parse_args()
    prompt = read_prompt(args)
    if args.model == "gpt-image-2" and args.background == "transparent":
        raise SystemExit("gpt-image-2 does not support --background transparent.")

    out_dir = Path(args.out_dir)
    preferred_basename = validate_basename(args.basename or make_default_basename(prompt))
    basename = preferred_basename
    ext = "jpg" if args.output_format == "jpeg" else args.output_format
    final_path = out_dir / f"{basename}-final.{ext}"
    manifest_path = out_dir / f"{basename}-manifest.json"
    payload = build_payload(args, prompt)
    base_url = resolve_base_url()
    api_key, api_key_source = resolve_api_key()
    network_warnings: list[dict[str, Any]] = []

    def add_network_warning(code: str, message: str, target_url: str) -> None:
        warning = {
            "code": code,
            "message": message,
            "url": sanitize_url(target_url, preserve_path=True),
        }
        signature = (warning["code"], warning["url"])
        if not any(
            (existing.get("code"), existing.get("url")) == signature
            for existing in network_warnings
        ):
            network_warnings.append(warning)

    planned = {
        "mode": "dry-run" if args.dry_run else "live",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_url": sanitize_url(base_url, preserve_path=True),
        "api_key_source": api_key_source,
        "api_key_set": bool(api_key),
        "payload": payload,
        "paths": {
            "out_dir": str(out_dir),
            "final": str(final_path),
            "manifest": str(manifest_path),
            "partial_pattern": str(out_dir / f"{basename}-partial-<index>.{ext}"),
        },
    }

    if args.dry_run:
        emit_json(planned, secrets=(api_key,), indent=2)
        return 0

    if not api_key:
        raise SystemExit("GENIMG2_API_KEY or OPENAI_API_KEY is not set. Re-run with --dry-run or set the key locally.")

    url = build_images_url(base_url)
    basename = reserve_output_basename(
        out_dir,
        preferred_basename,
        overwrite=args.overwrite,
    )
    final_path = out_dir / f"{basename}-final.{ext}"
    manifest_path = out_dir / f"{basename}-manifest.json"
    planned["paths"] = {
        "out_dir": str(out_dir),
        "final": str(final_path),
        "manifest": str(manifest_path),
        "partial_pattern": str(out_dir / f"{basename}-partial-<index>.{ext}"),
    }
    if urlsplit(url).scheme.lower() == "http":
        add_network_warning(
            "insecure_http",
            "The generation endpoint uses unencrypted HTTP.",
            url,
        )
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    timeout = httpx.Timeout(
        connect=60.0,
        read=args.read_timeout,
        write=60.0,
        pool=60.0,
    )
    request_id = None
    saved: list[dict[str, Any]] = []
    payload_errors: list[dict[str, Any]] = []
    partial_index = 0
    candidate_batch_index = 0
    extra_final_index = 2
    final_saved = False
    stream_done = False
    stream_error_seen = False
    protocol_error_seen = False
    final_event_seen = False
    response_content_type = None
    response_mode = None
    response_url = url
    stream_tail_warning: dict[str, Any] | None = None
    run_budget = RunBudget()

    def write_manifest_file() -> None:
        manifest = planned | {
            "saved": saved,
            "errors": payload_errors,
            "stream_done": stream_done,
            "stream_error_seen": stream_error_seen,
            "protocol_error_seen": protocol_error_seen,
            "final_event_seen": final_event_seen,
            "final_ready": final_saved,
            "response_content_type": response_content_type,
            "response_mode": response_mode,
            "network_warnings": network_warnings,
            "stream_tail_warning": stream_tail_warning,
        }
        if request_id:
            manifest["request_id"] = request_id
        atomic_write_bytes(
            manifest_path,
            json.dumps(
                redact_structure(manifest, (api_key,)),
                indent=2,
                ensure_ascii=False,
            ).encode("utf-8"),
        )

    try:
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:

            def process_event(event_obj: dict[str, Any], default_final: bool = False) -> None:
                nonlocal partial_index
                nonlocal candidate_batch_index
                nonlocal extra_final_index
                nonlocal final_saved
                nonlocal stream_error_seen
                nonlocal final_event_seen

                event_types = get_event_types(event_obj)
                event_name = " | ".join(
                    redact_text(event_type, (api_key,)) for event_type in event_types
                ) or (
                    "json_response" if default_final else "unknown"
                )
                error_value = find_error_value(event_obj)
                terminal_error = is_terminal_error_event(event_types)
                if error_value or terminal_error:
                    if isinstance(error_value, dict):
                        message = error_value.get("message") or json.dumps(error_value, ensure_ascii=False)
                    elif error_value:
                        message = str(error_value)
                    else:
                        message = (
                            event_obj.get("message")
                            or event_obj.get("detail")
                            or f"Terminal error event: {event_name}"
                        )
                    error_record = {
                        "error": "StreamError",
                        "event_type": event_name,
                        "request_id": request_id,
                        "message": redact_text(message, (api_key,)),
                    }
                    payload_errors.append(error_record)
                    stream_error_seen = True
                    emit_json(error_record, secrets=(api_key,), file=sys.stderr)
                    return

                items, item_errors = extract_items(event_obj)
                for item_error in item_errors:
                    error_record = {
                        "error": "ImageItemError",
                        "event_type": event_name,
                        "request_id": request_id,
                        "message": redact_text(item_error, (api_key,)),
                    }
                    payload_errors.append(error_record)
                    emit_json(error_record, secrets=(api_key,), file=sys.stderr)
                event_partial = is_partial_event(event_types)
                event_transient = is_transient_event(event_types)
                event_final = is_final_event(event_types) or (
                    default_final and not event_partial and not event_transient
                )
                candidate_batch = None
                if event_final:
                    final_event_seen = True
                if not items:
                    emit_json(
                        {
                            "type": "event_ignored",
                            "event_type": event_name,
                            "keys": sorted(event_obj.keys()),
                            "reason": "no_image_payload",
                        },
                        secrets=(api_key,),
                    )
                    return

                for item in items:
                    inherited_preview = is_partial_event(
                        list(item.inherited_types)
                    ) or is_transient_event(list(item.inherited_types))
                    item_state = classify_image_item(
                        item,
                        event_types,
                        default_final and not inherited_preview,
                    )
                    item_types = list(item.inherited_types)
                    for item_type in item.direct_types:
                        if item_type not in item_types:
                            item_types.append(item_type)
                    item_final = item_state == "final"
                    item_candidate = item_state == "candidate"
                    if item_candidate and candidate_batch is None:
                        candidate_batch = candidate_batch_index
                        candidate_batch_index += 1
                    if is_final_event(list(item.direct_types)) or is_final_event(
                        list(item.inherited_types)
                    ):
                        final_event_seen = True

                    first_final = item_final and not final_saved
                    additional_final = item_final and final_saved
                    if first_final:
                        path = final_path
                    elif additional_final:
                        path = out_dir / f"{basename}-final-{extra_final_index}.{ext}"
                    else:
                        path = out_dir / f"{basename}-partial-{partial_index}.{ext}"

                    try:
                        item_url = item.url
                        if (
                            isinstance(item_url, str)
                            and item_url
                            and item_url[:5].lower() != "data:"
                            and not urlsplit(item_url).scheme
                        ):
                            item_url = urljoin(response_url, item_url)
                        item_payload = {
                            "b64_json": item.b64_json,
                            "url": item_url,
                        }
                        source, image_format = write_image_item(
                            item_payload,
                            path,
                            args.output_format,
                            run_budget,
                            add_network_warning,
                        )
                    except ResourceLimitError as exc:
                        error_record = {
                            "error": "ResourceLimitError",
                            "event_type": event_name,
                            "request_id": request_id,
                            "message": str(exc),
                        }
                        payload_errors.append(error_record)
                        emit_json(error_record, secrets=(api_key,), file=sys.stderr)
                        return
                    except ValueError as exc:
                        error_record = {
                            "error": "ImagePayloadError",
                            "event_type": event_name,
                            "request_id": request_id,
                            "message": redact_text(exc, (api_key,)),
                        }
                        payload_errors.append(error_record)
                        emit_json(error_record, secrets=(api_key,), file=sys.stderr)
                        continue

                    if first_final:
                        final_saved = True
                        ready_record = {
                            "type": "final_ready",
                            "path": str(path),
                            "url": sanitize_url(item_url),
                            "request_id": request_id,
                            "source": source,
                            "format": image_format,
                        }
                        emit_json(ready_record, secrets=(api_key,))

                    record = {
                        "type": event_name,
                        "item_type": (
                            redact_text(" | ".join(item_types), (api_key,))
                            if item_types
                            else None
                        ),
                        "path": str(path),
                        "url": sanitize_url(item_url),
                        "revised_prompt": (
                            redact_text(item.revised_prompt, (api_key,))
                            if item.revised_prompt is not None
                            else None
                        ),
                        "source": source,
                        "format": image_format,
                    }
                    if additional_final:
                        record["final_index"] = extra_final_index
                        extra_final_index += 1
                    elif not item_final:
                        record["index"] = partial_index
                        record["candidate_final"] = item_candidate
                        if item_candidate and candidate_batch is not None:
                            record["candidate_batch"] = candidate_batch
                        partial_index += 1
                    saved.append(record)
                    emit_json(record, secrets=(api_key,))

            def emit_response_started(status_code: int) -> None:
                emit_json(
                    {
                        "type": "response_started",
                        "status_code": status_code,
                        "content_type": response_content_type,
                        "mode": response_mode,
                        "request_id": request_id,
                    },
                    secrets=(api_key,),
                )

            def consume_response_records(
                records,
                status_code: int,
                raw_content_type: str,
                parse_state: _SSEParseState,
            ) -> bool:
                nonlocal protocol_error_seen
                nonlocal response_mode
                nonlocal stream_done

                response_started = False
                normalized_content_type = raw_content_type.lower()
                header_sse = "text/event-stream" in normalized_content_type
                header_json = (
                    "application/json" in normalized_content_type
                    or "+json" in normalized_content_type
                )

                def start_response(mode: str) -> None:
                    nonlocal response_mode
                    nonlocal response_started

                    if not response_started:
                        response_mode = mode
                        emit_response_started(status_code)
                        response_started = True

                def report_invalid_stream_event(
                    event_text: str,
                    exc: json.JSONDecodeError,
                ) -> None:
                    nonlocal protocol_error_seen

                    error_record = {
                        "error": "InvalidStreamEvent",
                        "request_id": request_id,
                        "length": len(event_text),
                        "message": redact_text(exc, (api_key,)),
                    }
                    payload_errors.append(error_record)
                    protocol_error_seen = True
                    emit_json(error_record, secrets=(api_key,), file=sys.stderr)

                def report_invalid_json(
                    body: str,
                    exc: json.JSONDecodeError,
                ) -> None:
                    error_record = {
                        "error": "InvalidJSONResponse",
                        "request_id": request_id,
                        "message": redact_text(exc, (api_key,)),
                        "body_preview": redact_text(body[:500], (api_key,)),
                    }
                    payload_errors.append(error_record)
                    emit_json(error_record, secrets=(api_key,), file=sys.stderr)

                def report_unexpected_content(body: str) -> None:
                    error_record = {
                        "error": "UnexpectedContentType",
                        "status_code": status_code,
                        "content_type": response_content_type,
                        "request_id": request_id,
                        "message": "Expected an SSE or JSON response from the image generation endpoint.",
                        "body_preview": redact_text(body[:500], (api_key,)),
                    }
                    payload_errors.append(error_record)
                    emit_json(error_record, secrets=(api_key,), file=sys.stderr)

                for record in records:
                    if record.framed:
                        start_response("sse")
                        if record.data.strip() == "[DONE]":
                            stream_done = True
                            break
                        try:
                            event_obj = json.loads(record.data.lstrip("\ufeff"))
                        except json.JSONDecodeError as exc:
                            report_invalid_stream_event(record.data, exc)
                            continue
                    else:
                        try:
                            event_obj = json.loads(record.data.lstrip("\ufeff"))
                        except json.JSONDecodeError as exc:
                            sniffed_mode = sniff_response_mode(record.data)
                            if header_sse or sniffed_mode == "sse":
                                start_response("sse")
                                report_invalid_stream_event(record.data, exc)
                                continue
                            if not header_json and sniffed_mode == "json":
                                response_mode = "json"
                            if header_json or sniffed_mode == "json":
                                report_invalid_json(record.data, exc)
                            else:
                                report_unexpected_content(record.data)
                            stream_done = True
                            return False
                        start_response("json")

                    if not isinstance(event_obj, dict):
                        event_obj = {"data": event_obj}
                    if record.event_name:
                        event_obj["sse_event"] = record.event_name
                    process_event(event_obj, default_final=not record.framed)

                stream_done = True
                if response_started:
                    return True
                if parse_state.saw_sse_field or header_sse:
                    start_response("sse")
                    return True

                empty_error = json.JSONDecodeError("Expecting value", "", 0)
                if header_json:
                    report_invalid_json("", empty_error)
                else:
                    report_unexpected_content("")
                return False

            with stream_with_redirects(
                client,
                url,
                headers,
                payload,
                add_network_warning,
            ) as response:
                response_url = str(response.url)
                raw_request_id = (
                    response.headers.get("x-oneapi-request-id")
                    or response.headers.get("x-request-id")
                    or response.headers.get("openai-request-id")
                )
                request_id = redact_text(raw_request_id, (api_key,)) if raw_request_id else None
                raw_content_type = response.headers.get("content-type", "")
                response_content_type = redact_text(raw_content_type, (api_key,))
                if response.status_code >= 400:
                    response_mode = "http_error"
                    preview = bytearray()
                    body_truncated = False
                    for chunk in response.iter_bytes():
                        remaining = MAX_ERROR_PREVIEW_BYTES - len(preview)
                        if remaining > 0:
                            preview.extend(chunk[:remaining])
                        if len(chunk) > remaining:
                            body_truncated = True
                            break
                    preview_text = bytes(preview).decode("utf-8", errors="replace")
                    error_report = {
                        "error": "HTTPStatusError",
                        "status_code": response.status_code,
                        "request_id": request_id,
                        "message": redact_text(preview_text[:2000], (api_key,)),
                        "body_preview": redact_text(preview_text, (api_key,)),
                        "body_truncated": body_truncated,
                    }
                    payload_errors.append(error_report)
                    emit_json(error_report, secrets=(api_key,), file=sys.stderr)
                    write_manifest_file()
                    return 1

                parse_state = _SSEParseState()
                records = iter_sse_records(
                    iter_limited_response_lines(response, MAX_RESPONSE_BYTES),
                    state=parse_state,
                )
                if not consume_response_records(
                    records,
                    response.status_code,
                    raw_content_type,
                    parse_state,
                ):
                    write_manifest_file()
                    return 1
    except ResponseLimitError as exc:
        protocol_error_seen = True
        error_report = {
            "error": "ResponseLimitError",
            "request_id": request_id,
            "message": redact_text(exc, (api_key,)),
        }
        payload_errors.append(error_report)
        emit_json(error_report, secrets=(api_key,), file=sys.stderr)
        write_manifest_file()
        return 1
    except UnicodeDecodeError as exc:
        protocol_error_seen = True
        error_report = {
            "error": "InvalidResponseEncoding",
            "request_id": request_id,
            "message": redact_text(exc, (api_key,)),
        }
        payload_errors.append(error_report)
        emit_json(error_report, secrets=(api_key,), file=sys.stderr)
        write_manifest_file()
        return 1
    except httpx.HTTPError as exc:
        if final_saved and final_path.exists():
            stream_tail_warning = {
                "error": "StreamTailWarning",
                "cause": type(exc).__name__,
                "request_id": request_id,
                "message": redact_text(exc, (api_key,)),
            }
            emit_json(stream_tail_warning, secrets=(api_key,), file=sys.stderr)
        else:
            error_report = {
                "error": type(exc).__name__,
                "request_id": request_id,
                "message": redact_text(exc, (api_key,)),
            }
            payload_errors.append(error_report)
            emit_json(error_report, secrets=(api_key,), file=sys.stderr)
            write_manifest_file()
            return 1

    final_candidates = [record for record in saved if record.get("candidate_final")]
    if (
        not final_saved
        and stream_done
        and not stream_error_seen
        and not protocol_error_seen
        and final_candidates
    ):
        last_batch = final_candidates[-1].get("candidate_batch")
        last_batch_records = [
            record
            for record in final_candidates
            if record.get("candidate_batch") == last_batch
        ]
        promotion_count = max(args.n, len(last_batch_records))
        promotion_records = final_candidates[-promotion_count:]
        for index, candidate in enumerate(promotion_records, start=1):
            source_path = Path(candidate["path"])
            target_path = (
                final_path
                if index == 1
                else out_dir / f"{basename}-final-{index}.{ext}"
            )
            if not source_path.exists():
                continue
            source_bytes = source_path.read_bytes()
            try:
                run_budget.reserve(len(source_bytes))
            except ResourceLimitError as exc:
                error_record = {
                    "error": "ResourceLimitError",
                    "request_id": request_id,
                    "message": str(exc),
                }
                payload_errors.append(error_record)
                emit_json(error_record, secrets=(api_key,), file=sys.stderr)
                break
            atomic_write_bytes(target_path, source_bytes)
            promoted_record = {
                "type": "promoted_final",
                "path": str(target_path),
                "source_path": str(source_path),
                "source": candidate.get("source"),
                "format": candidate.get("format"),
            }
            if index > 1:
                promoted_record["final_index"] = index
            saved.append(promoted_record)
            emit_json(promoted_record, secrets=(api_key,))
            if index == 1:
                final_saved = True
                emit_json(
                    {
                        "type": "final_ready",
                        "path": str(target_path),
                        "request_id": request_id,
                        "source": candidate.get("source"),
                        "format": candidate.get("format"),
                    },
                    secrets=(api_key,),
                )

    write_manifest_file()
    if not final_saved or not final_path.exists():
        error_report = {
            "error": "NoFinalImageSaved",
            "request_id": request_id,
            "manifest": str(manifest_path),
            "message": "The stream completed without a final image payload.",
        }
        emit_json(error_report, secrets=(api_key,), file=sys.stderr)
        return 1
    emit_json({"manifest": str(manifest_path)}, secrets=(api_key,))
    return 0


if __name__ == "__main__":
    sys.exit(main())
