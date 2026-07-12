# GenImg2

Codex skill for generating images through an OpenAI-compatible streaming Images API.

The skill accepts raw Server-Sent Events and JSON fallback responses. It can sniff JSON
or SSE when a relay omits or mislabels `Content-Type`, expand bounded response wrappers,
and save base64, data-URL, URL-only, or multi-image payloads.

## Usage

Install runtime dependencies once:

```bash
python -m pip install -r requirements.txt
```

```bash
python scripts/stream_image.py \
  --prompt "A clean product photo of a matte ceramic mug on a stone surface" \
  --out-dir output/genimg2 \
  --basename mug \
  --model gpt-image-2 \
  --quality high \
  --size 1536x864 \
  --partial-images 3
```

Expected outputs:

- `output/genimg2/mug-final.png`
- `output/genimg2/mug-manifest.json`
- optional partial preview images if the endpoint emits them

Live runs atomically reserve the output group. The first run keeps `mug`; if that name is already reserved or has existing final/partial files, the script appends a timestamp and random run ID to the basename. This keeps repeated, concurrent, and multi-image runs separate. Read the emitted `final_ready.path` for the actual final filename. Pass `--overwrite` only to intentionally reuse and replace the exact requested basename. `--dry-run` never reserves a name or creates output files.

## Configuration

Base URL priority:

1. `GENIMG2_BASE_URL`
2. `OPENAI_BASE_URL`
3. `https://image.model-go.com/v1`

Origin-only values such as `https://image.model-go.com` automatically use the `/v1/images/generations` API path.

API key priority:

1. `IMAGE_MODEL_GO_API_KEY`
2. `GENIMG2_API_KEY`
3. `OPENAI_API_KEY`

The script never prints the API key value.

Returned URLs are sanitized in logs, downloads are unauthenticated, and base64/downloaded images are limited to 64 MiB each. Pillow must fully decode saved PNG, JPEG, or WebP bytes, dimensions are capped at 40 megapixels, and the detected format must match the request; an inaccurate HTTP image MIME header is treated as advisory.
