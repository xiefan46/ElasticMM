#!/usr/bin/env python3
"""
ElasticMM Server Launcher

Starts the ElasticMM server without automatic workload generation.
Designed for use with external benchmarking tools like vllm bench.

Usage:
    python scripts/start_server.py [--model MODEL_PATH] [--port PORT] [--gpus NUM_GPUS]
"""

import asyncio
import argparse
import signal
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elasticmm.system import ElasticMMSystem, SystemConfig, ConfigType


def parse_args():
    parser = argparse.ArgumentParser(description="Start ElasticMM Server")
    parser.add_argument(
        "--model",
        type=str,
        default="~/models/Qwen2.5-VL-7B-Instruct",
        help="Path to the model"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=10001,
        help="Proxy port (default: 10001)"
    )
    parser.add_argument(
        "--total-gpus",
        type=int,
        default=8,
        help="Total number of GPUs (default: 8)"
    )
    parser.add_argument(
        "--text-gpus",
        type=int,
        default=2,
        help="GPUs for text processing (default: 2)"
    )
    parser.add_argument(
        "--multimodal-gpus",
        type=int,
        default=6,
        help="GPUs for multimodal processing (default: 6)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="v0",
        choices=["v0", "v1"],
        help="Backend type (default: v0)"
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="GPU memory utilization (default: 0.9)"
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    # Create custom configuration
    config = SystemConfig(
        total_gpus=args.total_gpus,
        text_gpus=args.text_gpus,
        multimodal_gpus=args.multimodal_gpus,
        model_path=args.model,
        backend_type=args.backend,
        proxy_port=args.port,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    system = ElasticMMSystem(config=config, config_type=ConfigType.CUSTOM)

    # Signal handler for graceful shutdown
    shutdown_event = asyncio.Event()

    def signal_handler(signum, frame):
        print(f"\n[Server] Received signal {signum}, initiating shutdown...")
        shutdown_event.set()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        print("=" * 60)
        print("ElasticMM Server Starting...")
        print("=" * 60)
        print(f"  Model:      {args.model}")
        print(f"  Backend:    {args.backend}")
        print(f"  Proxy Port: {args.port}")
        print(f"  Total GPUs: {args.total_gpus}")
        print(f"  Text GPUs:  {args.text_gpus}")
        print(f"  MM GPUs:    {args.multimodal_gpus}")
        print("=" * 60)

        await system.start()

        print("\n" + "=" * 60)
        print("ELASTICMM_SERVER_READY")  # Marker for scripts to detect readiness
        print("=" * 60)
        print(f"Server is running at http://127.0.0.1:{args.port}")
        print("Endpoints:")
        print(f"  - POST /v1/chat/completions")
        print(f"  - POST /v1/completions")
        print(f"  - GET  /health")
        print("=" * 60)
        print("Press Ctrl+C to stop the server")
        print("=" * 60 + "\n")

        # Keep running until shutdown signal
        await shutdown_event.wait()

    except Exception as e:
        print(f"\n[Server] Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        print("\n[Server] Shutting down...")
        try:
            await asyncio.wait_for(system.stop(), timeout=30.0)
            print("[Server] Shutdown complete")
        except asyncio.TimeoutError:
            print("[Server] Shutdown timeout, forcing exit")
        except Exception as e:
            print(f"[Server] Shutdown error: {e}")


if __name__ == "__main__":
    asyncio.run(main())
