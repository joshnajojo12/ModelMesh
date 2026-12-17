# ModelMesh

OpenAI-compatible multi-provider LLM gateway. Routes requests to configured AI providers through a unified API.

## Current Status (P0+P1+P2)
- Health check endpoint
- Models listing endpoint
- Non-streaming chat completions with mock provider
- Streaming chat completions (SSE) with mock provider
- OpenAI SDK compatible (both streaming and non-streaming)

## Quick Start

```powershell
# Activate environment
.\.venv\Scripts\Activate.ps1

# Run server
python -m uvicorn app.main:app --port 8080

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