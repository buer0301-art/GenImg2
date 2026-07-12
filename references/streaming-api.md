# Streaming Image API Notes

GenImg2 uses raw SSE parsing because `image.model-go.com` can return OpenAI-compatible HTTP paths with non-OpenAI SDK event object names.

## Endpoint

```text
POST <base_url>/images/generations
Accept: text/event-stream
Content-Type: application/json
Authorization: Bearer <api_key>
```

Base URL priority:

1. `GENIMG2_BASE_URL`
2. `OPENAI_BASE_URL`
3. `https://image.model-go.com/v1`

If the configured value contains only the origin, the client inserts `/v1` before `/images/generations`.

API key priority:

1. `IMAGE_MODEL_GO_API_KEY`
2. `GENIMG2_API_KEY`
3. `OPENAI_API_KEY`

## Payload

Typical payload:

```json
{
  "model": "gpt-image-2",
  "prompt": "...",
  "n": 1,
  "stream": true,
  "partial_images": 3,
  "size": "1536x864",
  "quality": "high"
}
```

Use `quality: high` for final UI/product images. Use `quality: low` only for quick drafts.

## Response Formats

Official OpenAI SDK examples may expose events like:

- `image_generation.partial_image`
- `image_generation.completed`

The model-go compatible endpoint has been observed returning either form:

```text
data: {"object": "image.generation.chunk", "data": []}
data: {"object": "image.generation.result", "data": [{"b64_json": "...", "url": "..."}]}
data: {"type": "image_generation.completed", "b64_json": "...", "url": "..."}
data: [DONE]
```

Save the final file from either location:

```text
image.generation.result.data[0].b64_json
image_generation.completed.b64_json
```

The client also accepts JSON Images responses with image objects at the root or inside bounded approved wrappers: `data`, `output`, `outputs`, `result`, `results`, `response`, `images`, `image`, `artifacts`, and `generations`. Supported image fields include `b64_json`, `base64`, `image_base64`, `url`, `image_url`, and `download_url`; an approved container may also hold a direct base64, data-URL, or absolute HTTP(S) string. Ignore direct input/message/text/tool/audio nodes, but allow image-producing wrappers such as `text_to_image`. Record failed sibling items without discarding successful images. Do not search message/content trees; they can contain input images.

For SSE, collect the `event:` field plus JSON `object`, `type`, `event`, `status`, and `state` labels. Preserve item/wrapper state while expanding approved containers: an item marked partial or processing stays a preview even inside a broader completed JSON response. Explicit final labels take precedence over partial/chunk labels on the same item, while failed/error/incomplete/cancelled labels take precedence over final. A normal, well-formed EOF is a clean transport completion even when `[DONE]` is omitted; invalid SSE JSON blocks unknown-event promotion.

If `Content-Type` is missing or inaccurate, inspect the body. JSON, SSE, JSON labeled as SSE, and SSE labeled as JSON or `text/plain` are accepted; HTML and other unrelated bodies remain protocol errors.

Do not report success unless the final image file exists on disk.

Before a live request, reserve `<basename>-manifest.json` with exclusive creation. Keep the requested basename when it is free; when a manifest or matching final/partial artifact already exists, append a microsecond UTC timestamp and random run ID and reserve that group instead. Use the resolved basename for every final, partial, and manifest path in the run. Only explicit `--overwrite` may reuse the requested basename. Dry runs must not reserve output names. The emitted `final_ready.path` is authoritative.

Recommended client behavior:

1. When either recognized final event arrives, save the final image and emit `final_ready` immediately so the UI can display it.
2. Keep draining the SSE stream until `[DONE]` in the background.

URL-only payloads are fetched with an independent unauthenticated request. Strip userinfo/sensitive paths/query/fragment from logs, reject URL credentials, and limit redirects and bytes. Pillow-decoded file bytes and the requested output format are authoritative; images over 40 megapixels are rejected, and an inaccurate HTTP image MIME header is advisory. Data-URL MIME declarations are still enforced.

Codex usage requirement:

1. Start `scripts/stream_image.py` as a running shell session.
2. Poll stdout every 5-10 seconds while generation is running.
3. On the first `final_ready` JSON line, render the image path immediately in the conversation.
4. Only after rendering the image should Codex continue waiting for `[DONE]`, manifest output, dimension checks, or visual QA.
5. Do not introduce optional flags to choose this behavior. This is the default behavior for GenImg2.

## Diagnostics

Record request ids from these headers when present:

- `x-oneapi-request-id`
- `x-request-id`
- `openai-request-id`

Common failure meanings:

- `503 No available accounts`: relay matched the user but could not find an available upstream account/channel.
- Stream ends with no recognized final event: generation did not deliver a final image; retry once with the same stream path.
- Manifest exists but `saved` is empty: failure, not success.
- `ImagePayloadError`: the base64, URL download, MIME, image bytes, or requested format failed validation.
- `UnexpectedContentType`: the endpoint returned neither SSE nor JSON, commonly because the base URL resolved to a web page.
