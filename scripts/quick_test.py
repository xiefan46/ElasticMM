#!/usr/bin/env python3
"""
Quick Test Script for ElasticMM Server

Sends a few test requests to verify the server is working correctly.
Use this to debug before running full benchmarks.

Usage:
    python scripts/quick_test.py [--port PORT] [--model MODEL] [--num-requests N]
"""

import argparse
import asyncio
import aiohttp
import time
import json
import sys


async def send_chat_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int = 50,
    request_id: str = "test",
) -> dict:
    """Send a chat completion request and return timing info."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
    }

    start_time = time.perf_counter()
    ttft = None
    generated_text = ""
    token_count = 0

    try:
        async with session.post(url, json=payload) as response:
            if response.status != 200:
                error_text = await response.text()
                return {
                    "success": False,
                    "error": f"HTTP {response.status}: {error_text[:200]}",
                    "request_id": request_id,
                }

            async for line in response.content:
                line = line.decode("utf-8").strip()
                if not line or not line.startswith("data: "):
                    continue

                data_str = line[6:]  # Remove "data: " prefix
                if data_str == "[DONE]":
                    break

                try:
                    data = json.loads(data_str)
                    if "choices" in data and data["choices"]:
                        delta = data["choices"][0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            if ttft is None:
                                ttft = time.perf_counter() - start_time
                            generated_text += content
                            token_count += 1
                except json.JSONDecodeError:
                    continue

            end_time = time.perf_counter()
            total_time = end_time - start_time

            return {
                "success": True,
                "request_id": request_id,
                "ttft_ms": ttft * 1000 if ttft else None,
                "total_time_ms": total_time * 1000,
                "generated_text": generated_text,
                "token_count": token_count,
                "tpot_ms": (total_time - ttft) * 1000 / max(token_count - 1, 1)
                if ttft and token_count > 1
                else None,
            }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "request_id": request_id,
        }


async def test_health(session: aiohttp.ClientSession, base_url: str) -> bool:
    """Test the health endpoint."""
    try:
        async with session.get(f"{base_url}/health", timeout=5) as response:
            if response.status == 200:
                data = await response.json()
                print(f"  Health check: OK ({data})")
                return True
            else:
                print(f"  Health check: FAILED (HTTP {response.status})")
                return False
    except Exception as e:
        print(f"  Health check: FAILED ({e})")
        return False


async def main():
    parser = argparse.ArgumentParser(description="Quick test for ElasticMM server")
    parser.add_argument("--port", type=int, default=10001, help="Server port")
    parser.add_argument(
        "--model",
        type=str,
        default="~/models/Qwen2.5-VL-7B-Instruct",
        help="Model name/path",
    )
    parser.add_argument(
        "--num-requests", type=int, default=3, help="Number of test requests"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=50, help="Max tokens per request"
    )
    parser.add_argument(
        "--concurrent", type=int, default=1, help="Concurrent requests"
    )
    args = parser.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    chat_url = f"{base_url}/v1/chat/completions"

    print("=" * 60)
    print("ElasticMM Quick Test")
    print("=" * 60)
    print(f"Server URL: {base_url}")
    print(f"Model: {args.model}")
    print(f"Requests: {args.num_requests}")
    print(f"Concurrent: {args.concurrent}")
    print("=" * 60)

    # Test prompts
    prompts = [
        "What is 2 + 2?",
        "Hello, how are you?",
        "Explain machine learning in one sentence.",
        "What is the capital of France?",
        "Write a haiku about programming.",
    ]

    timeout = aiohttp.ClientTimeout(total=120)
    connector = aiohttp.TCPConnector(limit=args.concurrent)

    async with aiohttp.ClientSession(
        timeout=timeout, connector=connector
    ) as session:
        # Step 1: Health check
        print("\nStep 1: Health Check")
        print("-" * 40)
        if not await test_health(session, base_url):
            print("\nServer health check failed. Is the server running?")
            print(f"Try: curl {base_url}/health")
            sys.exit(1)

        # Step 2: Send test requests
        print("\nStep 2: Sending Test Requests")
        print("-" * 40)

        results = []
        successful = 0
        failed = 0

        for i in range(args.num_requests):
            prompt = prompts[i % len(prompts)]
            print(f"\nRequest {i + 1}/{args.num_requests}:")
            print(f"  Prompt: {prompt[:50]}...")

            result = await send_chat_request(
                session=session,
                url=chat_url,
                model=args.model,
                prompt=prompt,
                max_tokens=args.max_tokens,
                request_id=f"test_{i}",
            )

            results.append(result)

            if result["success"]:
                successful += 1
                print(f"  Status: SUCCESS")
                print(f"  TTFT: {result['ttft_ms']:.2f} ms" if result["ttft_ms"] else "  TTFT: N/A")
                print(f"  Total Time: {result['total_time_ms']:.2f} ms")
                print(f"  Tokens: {result['token_count']}")
                if result["tpot_ms"]:
                    print(f"  TPOT: {result['tpot_ms']:.2f} ms")
                print(f"  Response: {result['generated_text'][:100]}...")
            else:
                failed += 1
                print(f"  Status: FAILED")
                print(f"  Error: {result['error']}")

        # Step 3: Summary
        print("\n" + "=" * 60)
        print("Test Summary")
        print("=" * 60)
        print(f"Total Requests:  {args.num_requests}")
        print(f"Successful:      {successful}")
        print(f"Failed:          {failed}")

        if successful > 0:
            successful_results = [r for r in results if r["success"]]
            ttfts = [r["ttft_ms"] for r in successful_results if r["ttft_ms"]]
            total_times = [r["total_time_ms"] for r in successful_results]

            if ttfts:
                print(f"Avg TTFT:        {sum(ttfts) / len(ttfts):.2f} ms")
            print(f"Avg Total Time:  {sum(total_times) / len(total_times):.2f} ms")

        print("=" * 60)

        if failed > 0:
            print("\nSome requests failed. Check the server logs for details.")
            sys.exit(1)
        else:
            print("\nAll tests passed! Server is working correctly.")
            sys.exit(0)


if __name__ == "__main__":
    asyncio.run(main())
