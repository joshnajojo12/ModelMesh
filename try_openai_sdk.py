#!/usr/bin/env python
"""Test OpenAI SDK compatibility with ModelMesh.

Run this against a running ModelMesh server:
    python -m uvicorn app.main:app --port 8080
    python try_openai_sdk.py
"""

from openai import OpenAI


def main():
    # Configure OpenAI SDK to use ModelMesh as base URL
    # Note: Actual gateway authentication will be introduced in P3
    # For now, any string works as api_key
    client = OpenAI(
        base_url="http://localhost:8080/v1",
        api_key="anything",  # Required by SDK but not validated yet
    )

    print("Testing OpenAI SDK compatibility with ModelMesh...")
    print("=" * 50)

    # Basic chat completion
    try:
        response = client.chat.completions.create(
            model="auto",
            messages=[
                {"role": "user", "content": "Hello, ModelMesh!"}
            ],
            temperature=0.7,
            max_tokens=50,
        )
        print("[OK] Basic chat completion succeeded")
        print(f"  Model: {response.model}")
        print(f"  Response: {response.choices[0].message.content}")
        print(f"  Usage: {response.usage}")
        print(f"  ID: {response.id}")
    except Exception as e:
        print(f"[FAIL] Basic chat completion failed: {e}")
        return 1

    # Test with explicit model
    try:
        response = client.chat.completions.create(
            model="mock-1",
            messages=[
                {"role": "system", "content": "You are a test assistant."},
                {"role": "user", "content": "Say 'test passed'"}
            ],
        )
        print("\n[OK] Explicit model (mock-1) succeeded")
        print(f"  Response: {response.choices[0].message.content}")
    except Exception as e:
        print(f"\n[FAIL] Explicit model failed: {e}")
        return 1

    # Test model listing
    try:
        models = client.models.list()
        print("\n[OK] Model listing succeeded")
        model_ids = [m.id for m in models.data]
        print(f"  Available models: {model_ids}")
        assert "auto" in model_ids
        assert "mock-1" in model_ids
    except Exception as e:
        print(f"\n[FAIL] Model listing failed: {e}")
        return 1

    print("\n" + "=" * 50)
    print("All OpenAI SDK compatibility tests passed!")
    return 0


if __name__ == "__main__":
    exit(main())