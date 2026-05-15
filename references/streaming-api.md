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

## SSE Formats

Official OpenAI SDK examples may expose events like:

- `image_generation.partial_image`
- `image_generation.completed`

The model-go compatible endpoint has been observed returning:

```text
data: {"object": "image.generation.chunk", "data": []}
data: {"object": "image.generation.result", "data": [{"b64_json": "...", "url": "..."}]}
data: [DONE]
```

Save the final file from:

```text
image.generation.result.data[0].b64_json
```

Do not report success unless the final image file exists on disk.

Recommended client behavior:

1. When `image.generation.result` arrives, save the final image and emit `final_ready` immediately so the UI can display it.
2. Keep draining the SSE stream until `[DONE]` in the background.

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
- Stream ends with no `image.generation.result`: generation did not deliver a final image; retry once with the same stream path.
- Manifest exists but `saved` is empty: failure, not success.
