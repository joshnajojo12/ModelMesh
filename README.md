# ModelMesh

OpenAI-compatible multi-provider LLM gateway. Routes requests to configured AI providers through a unified API.

## Current Status (P0+P1+P2+P3)
- Health check endpoint
- Models listing endpoint
- Non-streaming chat completions with mock provider
- Streaming chat completions (SSE) with mock provider
- Gateway authentication with virtual API keys
- OpenAI SDK compatible (both streaming and non-streaming)

## Quick Start

```powershell
# Activate environment
.\.venv\Scripts\Activate.ps1

# Run server (no auth by default)
python -m uvicorn app.main:app --port 8080

# Run server with authentication enabled
$env:REQUIRE_AUTH="true"; python -m uvicorn app.main:app --port 8080

# Run tests
python -m pytest -q
```

## Test with OpenAI SDK (Non-Streaming)

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="anything")
print(client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Hello"}]) )
```

## Test with OpenAI SDK (Streaming)

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="anything")

stream = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello world"}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

## Authentication (P3)

ModelMesh uses virtual API keys to authenticate clients. These are gateway API keys (for clients calling ModelMesh), NOT provider API keys.

### With authentication disabled (default, `REQUIRE_AUTH=false`)
All endpoints work without authentication.

### With authentication enabled (`REQUIRE_AUTH=true`)
- `/health` - Public, no auth required
- `/dev/api-key` - Public, returns dev API key for local testing
- `/v1/models` - Requires `Authorization: Bearer <key>`
- `/v1/chat/completions` - Requires `Authorization: Bearer <key>`

### Getting a dev API key
When `DEV_MODE=true` and no keys are configured, a dev key is auto-generated:

```bash
# Get the dev key
curl http://localhost:8080/dev/api-key
# {"api_key": "mm-abc123...", "prefix": "Bearer "}

# Use it with curl
curl -H "Authorization: Bearer mm-abc123..." \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Hello"}]}' \
  http://localhost:8080/v1/chat/completions
```

### Using with OpenAI SDK (with auth)

```python
from openai import OpenAI

# Get the dev key from /dev/api-key or set MODELMESH_API_KEYS in .env
DEV_KEY = "mm-your-generated-key"

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key=DEV_KEY
)

# Non-streaming
response = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello"}]
)

# Streaming
stream = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello world"}],
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Configuring production keys
Set `MODELMESH_API_KEYS` in your `.env` file (comma-separated):
```env
REQUIRE_AUTH=true
MODELMESH_API_KEYS=mm-key1...,mm-key2...
```

Or use a file with pre-hashed keys (one per line):
```env
REQUIRE_AUTH=true
API_KEYS_FILE=/etc/modelmesh/api_keys.txt
```