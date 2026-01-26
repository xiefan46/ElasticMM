# ElasticMM Benchmark Scripts

This directory contains scripts for benchmarking ElasticMM using vLLM bench.

## Quick Start

```bash
# Run end-to-end benchmark with default settings
./scripts/bench_with_vllm.sh

# Or with custom options
./scripts/bench_with_vllm.sh --num-prompts 100 --request-rate 10
```

## Scripts

### 1. `bench_with_vllm.sh` - Main Benchmark Script

End-to-end benchmark script that:
1. Starts ElasticMM server
2. Waits for server readiness
3. Runs vLLM bench
4. Shows results summary
5. Cleans up resources

**Usage:**
```bash
./scripts/bench_with_vllm.sh [OPTIONS]
```

**Options:**
| Option | Default | Description |
|--------|---------|-------------|
| `--model PATH` | `~/models/Qwen2.5-VL-7B-Instruct` | Model path |
| `--port PORT` | `10001` | Proxy port |
| `--num-prompts N` | `50` | Number of test prompts |
| `--request-rate RATE` | `inf` | Requests per second |
| `--dataset NAME` | `random` | Dataset: `random`, `sharegpt`, `hf` |
| `--input-len N` | `128` | Input length (for random dataset) |
| `--output-len N` | `64` | Output length |
| `--total-gpus N` | `8` | Total GPUs |
| `--text-gpus N` | `2` | GPUs for text |
| `--multimodal-gpus N` | `6` | GPUs for multimodal |
| `--timeout SECONDS` | `600` | Server startup timeout |
| `--skip-cleanup` | `false` | Don't cleanup after test |

**Examples:**
```bash
# Basic benchmark with random prompts
./scripts/bench_with_vllm.sh --num-prompts 100

# Benchmark with controlled request rate
./scripts/bench_with_vllm.sh --num-prompts 200 --request-rate 5

# Use ShareGPT dataset
DATASET_PATH=/path/to/sharegpt.json ./scripts/bench_with_vllm.sh \
    --dataset sharegpt --num-prompts 100

# Custom GPU configuration
./scripts/bench_with_vllm.sh --total-gpus 4 --text-gpus 1 --multimodal-gpus 3
```

### 2. `start_server.py` - Server Launcher

Standalone script to start ElasticMM server for manual testing.

**Usage:**
```bash
python scripts/start_server.py [OPTIONS]
```

**Options:**
| Option | Default | Description |
|--------|---------|-------------|
| `--model PATH` | `~/models/Qwen2.5-VL-7B-Instruct` | Model path |
| `--port PORT` | `10001` | Proxy port |
| `--total-gpus N` | `8` | Total GPUs |
| `--text-gpus N` | `2` | Text GPUs |
| `--multimodal-gpus N` | `6` | Multimodal GPUs |
| `--backend TYPE` | `v0` | Backend: `v0` or `v1` |

**Example:**
```bash
# Start server in foreground
python scripts/start_server.py --model /path/to/model --port 10001

# Then in another terminal, run vllm bench manually
vllm bench serve \
    --model /path/to/model \
    --backend openai-chat \
    --endpoint /v1/chat/completions \
    --port 10001 \
    --dataset-name random \
    --num-prompts 50
```

### 3. `quick_test.py` - Quick Server Test

Sends a few test requests to verify server is working. Useful for debugging.

**Usage:**
```bash
python scripts/quick_test.py [OPTIONS]
```

**Options:**
| Option | Default | Description |
|--------|---------|-------------|
| `--port PORT` | `10001` | Server port |
| `--model MODEL` | `~/models/Qwen2.5-VL-7B-Instruct` | Model name |
| `--num-requests N` | `3` | Test requests to send |
| `--max-tokens N` | `50` | Max tokens per request |

**Example:**
```bash
# Test running server
python scripts/quick_test.py --port 10001 --num-requests 5
```

## Output

Benchmark results are saved to:
```
bench_logs/
├── server_YYYYMMDD_HHMMSS.log    # Server logs
├── bench_YYYYMMDD_HHMMSS.log     # Benchmark logs
└── results/
    └── elasticmm_bench_YYYYMMDD_HHMMSS.json  # Results JSON
```

## Key Metrics

The benchmark measures:
- **TTFT (Time to First Token)**: Latency until first token is generated
- **TPOT (Time per Output Token)**: Average time per token after the first
- **Request Throughput**: Requests per second
- **Output Throughput**: Tokens per second

## Troubleshooting

### Server fails to start
```bash
# Check if Ray is running
ray status

# Force stop Ray
ray stop --force

# Check GPU availability
nvidia-smi
```

### Connection refused
```bash
# Check if server is listening
curl http://127.0.0.1:10001/health

# Check server logs
tail -f bench_logs/server_*.log
```

### Out of memory
```bash
# Reduce GPU memory utilization
python scripts/start_server.py --gpu-memory-utilization 0.8

# Or reduce batch size in vllm bench
vllm bench serve ... --max-concurrency 8
```

## Notes

1. **vllm bench requirement**: This script requires `vllm` to be installed with the `vllm bench` CLI available.

2. **GPU configuration**: Ensure `total_gpus = text_gpus + multimodal_gpus` and your system has enough GPUs.

3. **Model compatibility**: The scripts are tested with Qwen2.5-VL models. Other models may require adjustments.
