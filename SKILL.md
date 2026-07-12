---
name: genimg2
description: "Generate images through an OpenAI-compatible Images API using raw SSE streaming and reliable file saving. Use when the user explicitly asks for GenImg2, stream/streaming image generation, partial image previews, gpt-image-2 API generation, image.model-go generation, or a reusable API-backed image-generation skill rather than Codex's built-in image_gen tool."
---

# GenImg2

Generate images with an OpenAI-compatible Images API streaming endpoint and save the final image to disk.

This skill exists for the `image.model-go.com` style streaming response. Do not use the OpenAI Python SDK event iterator as the primary path: this endpoint may stream custom SSE objects such as `image.generation.chunk` and `image.generation.result`, not only official SDK event types.

## Default Path

Use `scripts/stream_image.py`. It requires `httpx` and Pillow, sends `stream: true`, accepts raw SSE or a JSON fallback response, sniffs mislabeled response bodies, and saves validated PNG, JPEG, or WebP bytes from base64, data URLs, or returned image URLs.

Default behavior is two-phase:

1. Print `final_ready` immediately after the final image is saved so the caller can display it.
2. Continue reading the stream until `[DONE]` so relay/accounting state can finish cleanly.

Codex invocation rule:

- Run the script as a long-running command session and poll stdout every 5-10 seconds.
- As soon as stdout contains `{"type":"final_ready", ...}`, send the saved image to the user immediately with Markdown image syntax.
- Do not wait for `[DONE]`, manifest writing, file dimension checks, or visual inspection before showing the image.
- After showing the image, keep draining or poll the command to completion when possible, then report manifest/request metadata separately.
- Do not add mode flags that change this default. The default is already: show on `final_ready`, then finish `[DONE]` handling in the background.

```bash
python "${CODEX_HOME:-$HOME/.codex}/skills/genimg2/scripts/stream_image.py" \
  --prompt "A clean product photo of a matte ceramic mug on a stone surface" \
  --out-dir output/genimg2 \
  --basename mug \
  --model gpt-image-2 \
  --quality high \
  --size 1536x864 \
  --partial-images 3
```

Expected outputs:

- `<out-dir>/<basename>-final.png`
- optional `<out-dir>/<basename>-final-<index>.png` files when one final event contains multiple images
- `<out-dir>/<basename>-manifest.json`
- optional `<out-dir>/<basename>-partial-<index>.png` files if the endpoint emits image partials

The script atomically reserves an output group before each live request. The first run keeps the requested basename; repeated or concurrent runs append a timestamp and random run ID so final, partial, and manifest files cannot overwrite an earlier run. Treat `final_ready.path` as the authoritative filename. Use `--overwrite` only when replacing the requested basename is intentional. Dry runs do not reserve names or create files.

If no final image is saved, treat the run as failed even if a manifest exists. After a recognized final event is saved, the image is ready to display even if the stream is still draining toward `[DONE]`.

## Base URL

Resolve the API base URL in this order:

1. `GENIMG2_BASE_URL`
2. `OPENAI_BASE_URL`
3. `https://image.model-go.com/v1`

An origin-only URL such as `https://image.model-go.com` is normalized to include `/v1` before the endpoint path is appended.

The endpoint called is:

```text
POST <base_url>/images/generations
```

## API Key

Resolve the API key in this order:

1. `IMAGE_MODEL_GO_API_KEY`
2. `GENIMG2_API_KEY`
3. `OPENAI_API_KEY`

Never print the key value. Dry-run and manifest output may show only `api_key_source` and `api_key_set`.

External error text is redacted before logging, and saved image URLs omit userinfo, sensitive paths, query strings, and fragments.

## Workflow

1. Confirm the user wants GenImg2 or streaming/API-backed image generation.
2. Shape the prompt clearly: intended use, aspect ratio, subject, composition, style, exact visible UI/text if needed, and avoid list.
3. Prefer stable endpoint parameters:
   - `--model gpt-image-2`
   - `--partial-images 3`
   - `--quality high` for final assets
   - use the size the endpoint actually supports; verify the saved image dimensions with `file` or Pillow.
4. Run `scripts/stream_image.py`.
5. Poll stdout while the command is still running.
6. When `{"type":"final_ready", ...}` appears, display that image path immediately.
7. After the image is already shown, verify the real final image file from `final_ready.path`. Do not infer the path from the requested basename or report success from the manifest alone.
8. Inspect the image when visual correctness matters. If dimensions are wrong but the image is otherwise good, either regenerate with a supported size or explicitly post-process and report that fact.
9. Report the final image path, request id, model, size, quality, and whether partial images were saved.

## Failure Rules

- If the script exits with `NoFinalImageSaved`, do not claim an image was generated.
- If the endpoint returns `503 No available accounts`, report the `x-oneapi-request-id` from the error output and stop.
- If a stream is cut off before a recognized final event, retry once with the same prompt and a longer wait; do not switch to non-streaming unless the user asks.
- A manifest with `"saved": []` is not a successful image generation.
- Partial, preview, intermediate, progress, and error events must never be promoted to final output.
- Per-item or wrapper partial/processing state overrides a broader JSON completion response, so completed and preview items in the same batch are saved separately.
- Failed, rejected, incomplete, cancelled, aborted, and other negative `object`, `type`, `event`, `status`, or `state` labels override conflicting completion labels.
- Invalid SSE JSON blocks unknown-event fallback promotion. A normal, well-formed EOF remains a valid completion when `[DONE]` is omitted.

## Response Format Notes

This endpoint may emit SSE events like:

```text
data: {"object": "image.generation.chunk", ...}
data: {"object": "image.generation.result", "data": [{"b64_json": "...", "url": "..."}]}
data: {"type": "image_generation.completed", "b64_json": "...", "url": "..."}
data: [DONE]
```

The final image may be nested at `image.generation.result.data[0].b64_json` or provided as top-level `b64_json` on `image_generation.completed`.

The parser also accepts a non-streaming JSON Images response. It performs bounded expansion only through approved wrappers: `data`, `output`, `outputs`, `result`, `results`, `response`, `images`, `image`, `artifacts`, and `generations`. Image objects may use `b64_json`, `base64`, `image_base64`, `url`, `image_url`, or `download_url`; approved containers may also hold a direct base64, data-URL, or absolute HTTP(S) string. Direct `input_image`, message, text, tool, and audio nodes are ignored, while image-producing wrappers such as `text_to_image` remain eligible. A failed sibling image item is recorded without discarding other successful items. The parser deliberately does not scan message/content trees, because those may contain input images rather than generated output.

The response body is sniffed when `Content-Type` is missing or inaccurate, including JSON labeled as SSE and SSE labeled as JSON or `text/plain`.

URL-only results are downloaded without the API Authorization header. Downloads reject URL credentials, follow at most five redirects, and cap content at 64 MiB. Pillow must fully verify and decode PNG, JPEG, or WebP bytes, dimensions are capped at 40 megapixels, and the detected format must match the request. A run saves at most 32 images and 256 MiB of image data. HTTP and non-global image hosts remain compatible but produce structured network warnings. The HTTP MIME header is advisory because relays and object stores commonly mislabel otherwise valid images. Base64 and data-URL payloads use the same 64 MiB decoded limit, and data-URL MIME declarations remain validated.

## References

- `references/streaming-api.md`: OpenAI-compatible and image.model-go SSE response notes.
- Codex's built-in image-generation guidance: prompt shaping, transparent-background guardrails, and project asset save policy.
