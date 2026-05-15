---
name: genimg2
description: "Generate images through an OpenAI-compatible Images API using raw SSE streaming and reliable file saving. Use when the user explicitly asks for GenImg2, stream/streaming image generation, partial image previews, gpt-image-2 API generation, image.model-go generation, or a reusable API-backed image-generation skill rather than Codex's built-in image_gen tool."
---

# GenImg2

Generate images with an OpenAI-compatible Images API streaming endpoint and save the final image to disk.

This skill exists for the `image.model-go.com` style streaming response. Do not use the OpenAI Python SDK event iterator as the primary path: this endpoint may stream custom SSE objects such as `image.generation.chunk` and `image.generation.result`, not only official SDK event types.

## Default Path

Use `scripts/stream_image.py`. It sends `stream: true`, reads raw SSE, and saves the final `b64_json` image from `image.generation.result`.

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
python /Users/chuxin/.codex/skills/genimg2/scripts/stream_image.py \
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
- `<out-dir>/<basename>-manifest.json`
- optional `<out-dir>/<basename>-partial-<index>.png` files if the endpoint emits image partials

If no final image is saved, treat the run as failed even if a manifest exists. After `image.generation.result` is saved, the image is ready to display even if the stream is still draining toward `[DONE]`.

## Base URL

Resolve the API base URL in this order:

1. `GENIMG2_BASE_URL`
2. `OPENAI_BASE_URL`
3. `https://image.model-go.com/v1`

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
7. After the image is already shown, verify a real final image file exists at `<basename>-final.<ext>`. Do not report success from the manifest alone.
8. Inspect the image when visual correctness matters. If dimensions are wrong but the image is otherwise good, either regenerate with a supported size or explicitly post-process and report that fact.
9. Report the final image path, request id, model, size, quality, and whether partial images were saved.

## Failure Rules

- If the script exits with `NoFinalImageSaved`, do not claim an image was generated.
- If the endpoint returns `503 No available accounts`, report the `x-oneapi-request-id` from the error output and stop.
- If a stream is cut off before `image.generation.result`, retry once with the same prompt and a longer wait; do not switch to non-streaming unless the user asks.
- A manifest with `"saved": []` is not a successful image generation.

## Response Format Notes

This endpoint may emit SSE events like:

```text
data: {"object": "image.generation.chunk", ...}
data: {"object": "image.generation.result", "data": [{"b64_json": "...", "url": "..."}]}
data: [DONE]
```

The final image should be saved from `image.generation.result.data[0].b64_json`.

Official OpenAI streams may instead use `image_generation.partial_image` and `image_generation.completed`; those are reference behavior, not the only supported behavior for this skill.

## References

- `references/streaming-api.md`: OpenAI-compatible and image.model-go SSE response notes.
- `/Users/chuxin/.codex/skills/.system/imagegen/SKILL.md`: prompt shaping, transparent-background guardrails, and project asset save policy.
