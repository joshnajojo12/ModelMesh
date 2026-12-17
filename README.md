# ModelMesh

OpenAI-compatible multi-provider LLM gateway. Routes requests to configured AI providers through a unified API.

## Current Status (P0+P1)
- Health check endpoint
- Models listing endpoint
- Non-streaming chat completions with mock provider
- OpenAI SDK compatible

## Quick Start

```powershell
# Activate environment
.\.venv\Scripts\Activate.ps1

# Run server
python -m uvicorn app.main:app --port 8080

# Run tests
python -m pytest -q
```

## Test with OpenAI SDK
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="anything")
print(client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Hello"}]) )
```