# GenImg2

Codex skill for generating images through an OpenAI-compatible streaming Images API.

The skill uses raw Server-Sent Events parsing so it can work with endpoints that emit
custom image events such as `image.generation.chunk` and `image.generation.result`.

## Usage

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

## Configuration

Base URL priority:

1. `GENIMG2_BASE_URL`
2. `OPENAI_BASE_URL`
3. `https://image.model-go.com/v1`

API key priority:

1. `IMAGE_MODEL_GO_API_KEY`
2. `GENIMG2_API_KEY`
3. `OPENAI_API_KEY`

The script never prints the API key value.
