#!/usr/bin/env python3
"""Stream image generation over raw SSE and save partial/final images."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://image.model-go.com/v1"


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    return value[:60] or "image"


def read_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        return Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if args.prompt:
        return args.prompt.strip()
    raise SystemExit("Provide --prompt or --prompt-file.")


def resolve_base_url() -> str:
    return os.environ.get("GENIMG2_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL


def resolve_api_key() -> tuple[str | None, str | None]:
    if os.environ.get("IMAGE_MODEL_GO_API_KEY"):
        return os.environ["IMAGE_MODEL_GO_API_KEY"], "IMAGE_MODEL_GO_API_KEY"
    if os.environ.get("GENIMG2_API_KEY"):
        return os.environ["GENIMG2_API_KEY"], "GENIMG2_API_KEY"
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"], "OPENAI_API_KEY"
    return None, None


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
    parser.add_argument("--dry-run", action="store_true", help="Print planned payload and paths only.")
    parser.add_argument(
        "--exit-after-final",
        action="store_true",
        help="Exit as soon as the final image is saved instead of waiting for [DONE].",
    )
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


def iter_sse_events(response: httpx.Response):
    data_lines: list[str] = []
    for line in response.iter_lines():
        if line is None:
            continue
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines = []
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        yield "\n".join(data_lines)


def extract_items(event_obj: dict[str, Any]) -> list[dict[str, Any]]:
    data = event_obj.get("data")
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict) and item.get("b64_json")]
    return []


def write_b64_image(b64_json: str, path: Path) -> None:
    path.write_bytes(base64.b64decode(b64_json))


def main() -> int:
    args = parse_args()
    prompt = read_prompt(args)
    if args.model == "gpt-image-2" and args.background == "transparent":
        raise SystemExit("gpt-image-2 does not support --background transparent.")

    out_dir = Path(args.out_dir)
    basename = args.basename or slugify(prompt)
    ext = "jpg" if args.output_format == "jpeg" else args.output_format
    final_path = out_dir / f"{basename}-final.{ext}"
    manifest_path = out_dir / f"{basename}-manifest.json"
    payload = build_payload(args, prompt)
    base_url = resolve_base_url()
    api_key, api_key_source = resolve_api_key()

    planned = {
        "mode": "dry-run" if args.dry_run else "live",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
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
        print(json.dumps(planned, indent=2, ensure_ascii=False))
        return 0

    if not api_key:
        raise SystemExit("GENIMG2_API_KEY or OPENAI_API_KEY is not set. Re-run with --dry-run or set the key locally.")

    out_dir.mkdir(parents=True, exist_ok=True)
    url = base_url.rstrip("/") + "/images/generations"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    timeout = httpx.Timeout(connect=60.0, read=None, write=60.0, pool=60.0)
    request_id = None
    saved: list[dict[str, Any]] = []
    partial_index = 0
    final_saved = False
    stream_done = False

    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", url, headers=headers, json=payload) as response:
                request_id = (
                    response.headers.get("x-oneapi-request-id")
                    or response.headers.get("x-request-id")
                    or response.headers.get("openai-request-id")
                )
                if response.status_code >= 400:
                    error_report = {
                        "error": "HTTPStatusError",
                        "status_code": response.status_code,
                        "request_id": request_id,
                        "message": response.text,
                    }
                    print(json.dumps(error_report, ensure_ascii=False), file=sys.stderr)
                    return 1

                for event_text in iter_sse_events(response):
                    if event_text == "[DONE]":
                        stream_done = True
                        break
                    try:
                        event_obj = json.loads(event_text)
                    except json.JSONDecodeError:
                        continue

                    items = extract_items(event_obj)
                    if not items:
                        continue

                    event_type = event_obj.get("object", "")
                    for item in items:
                        b64_json = item["b64_json"]
                        if event_type == "image.generation.result" and not final_saved:
                            write_b64_image(b64_json, final_path)
                            final_saved = True
                            record = {
                                "type": event_type,
                                "path": str(final_path),
                                "url": item.get("url"),
                                "revised_prompt": item.get("revised_prompt"),
                            }
                            ready_record = {
                                "type": "final_ready",
                                "path": str(final_path),
                                "url": item.get("url"),
                                "request_id": request_id,
                            }
                            print(json.dumps(ready_record, ensure_ascii=False), flush=True)
                        else:
                            path = out_dir / f"{basename}-partial-{partial_index}.{ext}"
                            write_b64_image(b64_json, path)
                            record = {
                                "type": event_type or "partial",
                                "index": partial_index,
                                "path": str(path),
                                "url": item.get("url"),
                                "revised_prompt": item.get("revised_prompt"),
                            }
                            partial_index += 1
                        saved.append(record)
                        print(json.dumps(record, ensure_ascii=False), flush=True)
                        if final_saved and args.exit_after_final:
                            break
                    if final_saved and args.exit_after_final:
                        break
    except httpx.HTTPError as exc:
        error_report = {
            "error": type(exc).__name__,
            "request_id": request_id,
            "message": str(exc),
        }
        print(json.dumps(error_report, ensure_ascii=False), file=sys.stderr)
        return 1

    if not final_saved and saved:
        last_path = Path(saved[-1]["path"])
        if last_path.exists() and last_path != final_path:
            final_path.write_bytes(last_path.read_bytes())
            final_saved = True
            saved.append({"type": "promoted_final", "path": str(final_path)})
            print(json.dumps({"type": "promoted_final", "path": str(final_path)}, ensure_ascii=False), flush=True)

    manifest = planned | {"saved": saved, "stream_done": stream_done, "final_ready": final_saved}
    if request_id:
        manifest["request_id"] = request_id
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    if not final_saved or not final_path.exists():
        error_report = {
            "error": "NoFinalImageSaved",
            "request_id": request_id,
            "manifest": str(manifest_path),
            "message": "The stream completed without a final image payload.",
        }
        print(json.dumps(error_report, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({"manifest": str(manifest_path)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
