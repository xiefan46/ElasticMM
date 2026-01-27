#!/bin/bash
###############################################################################
# ElasticMM End-to-End Benchmark Script with vLLM Bench
#
# This script:
#   1. Starts the ElasticMM server (using server conda env with vllm 0.10.1)
#   2. Waits for the server to be ready
#   3. Runs vllm bench serve (using bench conda env with latest vllm)
#   4. Cleans up all resources
#
# Usage:
#   ./scripts/bench_with_vllm.sh [OPTIONS]
#
# Options:
#   --model PATH          Model path (default: ~/models/Qwen2.5-VL-7B-Instruct)
#   --port PORT           Proxy port (default: 10001)
#   --num-prompts N       Number of prompts to test (default: 50)
#   --request-rate RATE   Requests per second (default: inf)
#   --dataset NAME        Dataset name: random, sharegpt, hf (default: hf)
#   --dataset-path PATH   Dataset path for hf/sharegpt (default: Lin-Chen/MMStar)
#   --hf-subset NAME      HuggingFace dataset subset (default: none)
#   --hf-split NAME       HuggingFace dataset split (default: val)
#   --input-len N         Input length for random dataset (default: 128)
#   --output-len N        Output length for random dataset (default: 64)
#   --total-gpus N        Total GPUs (default: 8)
#   --text-gpus N         Text GPUs (default: 2)
#   --multimodal-gpus N   Multimodal GPUs (default: 6)
#   --timeout SECONDS     Server startup timeout (default: 600)
#   --server-env NAME     Conda env for server (default: current env)
#   --bench-env NAME      Conda env for vllm bench (default: current env)
#   --skip-cleanup        Don't cleanup after test
#   --help                Show this help message
#
# Environment Setup:
#   For multimodal benchmarks with VisionArena dataset, you need two envs:
#   1. Server env: ElasticMM with vllm 0.10.1
#   2. Bench env: Latest vllm for vllm bench (multimodal support)
#
#   Example:
#     conda create -n vllm_bench python=3.10
#     conda activate vllm_bench
#     pip install vllm  # latest version
#
#   Then run:
#     ./scripts/bench_with_vllm.sh --server-env epd --bench-env vllm_bench
#
###############################################################################

set -euo pipefail

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

###############################################################################
# Default Configuration
###############################################################################
MODEL="${MODEL:-~/models/Qwen2.5-VL-7B-Instruct}"
PORT="${PORT:-10001}"
NUM_PROMPTS="${NUM_PROMPTS:-100}"
REQUEST_RATE="${REQUEST_RATE:-inf}"
DATASET="${DATASET:-hf}"
DATASET_PATH="${DATASET_PATH:-Lin-Chen/MMStar}"
HF_SUBSET="${HF_SUBSET:-}"
HF_SPLIT="${HF_SPLIT:-val}"
INPUT_LEN="${INPUT_LEN:-128}"
OUTPUT_LEN="${OUTPUT_LEN:-64}"
TOTAL_GPUS="${TOTAL_GPUS:-8}"
TEXT_GPUS="${TEXT_GPUS:-2}"
MULTIMODAL_GPUS="${MULTIMODAL_GPUS:-6}"
TIMEOUT="${TIMEOUT:-600}"
SKIP_CLEANUP="${SKIP_CLEANUP:-false}"

# Conda environment settings (empty means use current environment)
SERVER_ENV="${SERVER_ENV:-}"
BENCH_ENV="${BENCH_ENV:-}"

# Conda base path (auto-detect)
CONDA_BASE="${CONDA_PREFIX%/*}"
if [[ "$CONDA_BASE" == *"/envs" ]]; then
    CONDA_BASE="${CONDA_BASE%/envs}"
fi

# Derived paths
LOG_DIR="${PROJECT_DIR}/bench_logs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
SERVER_LOG="${LOG_DIR}/server_${TIMESTAMP}.log"
BENCH_LOG="${LOG_DIR}/bench_${TIMESTAMP}.log"
RESULT_DIR="${LOG_DIR}/results"

# Process tracking
SERVER_PID=""

###############################################################################
# Helper Functions
###############################################################################

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

log_error() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR: $1" >&2
}

show_help() {
    head -50 "$0" | tail -45
    exit 0
}

# Run a command in a specified conda environment
# Usage: run_in_env ENV_NAME command args...
# If ENV_NAME is empty, runs in current environment
run_in_env() {
    local env_name="$1"
    shift

    if [ -z "$env_name" ]; then
        # No env specified, run directly
        "$@"
    else
        # Run in specified conda environment
        # Use conda run for clean environment activation
        conda run -n "$env_name" --no-capture-output "$@"
    fi
}

cleanup() {
    if [ "$SKIP_CLEANUP" = "true" ]; then
        log "Skipping cleanup (--skip-cleanup enabled)"
        return
    fi

    log "Cleaning up..."

    # Kill server process
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        log "Stopping server (PID: $SERVER_PID)..."
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        sleep 3
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            log "Force killing server..."
            kill -9 "$SERVER_PID" 2>/dev/null || true
        fi
    fi

    # Kill any remaining Python processes from this script
    pkill -f "start_server.py" 2>/dev/null || true

    # Stop Ray
    log "Stopping Ray..."
    ray stop --force 2>/dev/null || true

    log "Cleanup complete"
}

# Register cleanup on exit
trap cleanup EXIT INT TERM

wait_for_server() {
    local port=$1
    local timeout=$2
    local start_time=$(date +%s)

    log "Waiting for server to be ready on port $port (timeout: ${timeout}s)..."

    while true; do
        local current_time=$(date +%s)
        local elapsed=$((current_time - start_time))

        if [ $elapsed -ge $timeout ]; then
            log_error "Timeout waiting for server after ${timeout}s"
            return 1
        fi

        # Check if server log contains ready marker
        if grep -q "ELASTICMM_SERVER_READY" "$SERVER_LOG" 2>/dev/null; then
            log "Server ready marker detected"
            # Additional check: try to connect
            if curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$port/health" 2>/dev/null | grep -q "200"; then
                log "Server health check passed!"
                return 0
            fi
        fi

        # Show progress
        if [ $((elapsed % 30)) -eq 0 ] && [ $elapsed -gt 0 ]; then
            log "Still waiting... (${elapsed}s elapsed)"
            # Show last few lines of server log for debugging
            if [ -f "$SERVER_LOG" ]; then
                echo "--- Last 5 lines of server log ---"
                tail -5 "$SERVER_LOG" 2>/dev/null || true
                echo "-----------------------------------"
            fi
        fi

        sleep 2
    done
}

###############################################################################
# Parse Arguments
###############################################################################

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --num-prompts)
            NUM_PROMPTS="$2"
            shift 2
            ;;
        --request-rate)
            REQUEST_RATE="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --dataset-path)
            DATASET_PATH="$2"
            shift 2
            ;;
        --hf-subset)
            HF_SUBSET="$2"
            shift 2
            ;;
        --hf-split)
            HF_SPLIT="$2"
            shift 2
            ;;
        --input-len)
            INPUT_LEN="$2"
            shift 2
            ;;
        --output-len)
            OUTPUT_LEN="$2"
            shift 2
            ;;
        --total-gpus)
            TOTAL_GPUS="$2"
            shift 2
            ;;
        --text-gpus)
            TEXT_GPUS="$2"
            shift 2
            ;;
        --multimodal-gpus)
            MULTIMODAL_GPUS="$2"
            shift 2
            ;;
        --timeout)
            TIMEOUT="$2"
            shift 2
            ;;
        --skip-cleanup)
            SKIP_CLEANUP="true"
            shift
            ;;
        --server-env)
            SERVER_ENV="$2"
            shift 2
            ;;
        --bench-env)
            BENCH_ENV="$2"
            shift 2
            ;;
        --help|-h)
            show_help
            ;;
        *)
            log_error "Unknown option: $1"
            show_help
            ;;
    esac
done

###############################################################################
# Main Script
###############################################################################

log "========================================"
log "ElasticMM End-to-End Benchmark"
log "========================================"
log "Configuration:"
log "  Model:         $MODEL"
log "  Port:          $PORT"
log "  Num Prompts:   $NUM_PROMPTS"
log "  Request Rate:  $REQUEST_RATE"
log "  Dataset:       $DATASET"
log "  Dataset Path:  $DATASET_PATH"
log "  HF Subset:     ${HF_SUBSET:-none}"
log "  HF Split:      $HF_SPLIT"
log "  Input Length:  $INPUT_LEN"
log "  Output Length: $OUTPUT_LEN"
log "  Total GPUs:    $TOTAL_GPUS"
log "  Text GPUs:     $TEXT_GPUS"
log "  MM GPUs:       $MULTIMODAL_GPUS"
log "  Server Env:    ${SERVER_ENV:-current}"
log "  Bench Env:     ${BENCH_ENV:-current}"
log "========================================"

# Create directories
mkdir -p "$LOG_DIR" "$RESULT_DIR"
log "Log directory: $LOG_DIR"
log "Results directory: $RESULT_DIR"

###############################################################################
# Step 1: Clean previous state
###############################################################################
log ""
log "Step 1: Cleaning previous state..."
ray stop --force 2>/dev/null || true
pkill -f "start_server.py" 2>/dev/null || true
sleep 2
log "Previous state cleaned"

###############################################################################
# Step 2: Start ElasticMM Server
###############################################################################
log ""
log "Step 2: Starting ElasticMM server..."
if [ -n "$SERVER_ENV" ]; then
    log "Using conda environment: $SERVER_ENV"
fi
log "Server log: $SERVER_LOG"

cd "$PROJECT_DIR"

# Build server command
SERVER_CMD="python scripts/start_server.py \
    --model $MODEL \
    --port $PORT \
    --total-gpus $TOTAL_GPUS \
    --text-gpus $TEXT_GPUS \
    --multimodal-gpus $MULTIMODAL_GPUS"

# Use unbuffered output to ensure logs are written in real-time
if [ -n "$SERVER_ENV" ]; then
    # Run in specified conda environment
    PYTHONUNBUFFERED=1 conda run -n "$SERVER_ENV" --no-capture-output \
        python scripts/start_server.py \
        --model "$MODEL" \
        --port "$PORT" \
        --total-gpus "$TOTAL_GPUS" \
        --text-gpus "$TEXT_GPUS" \
        --multimodal-gpus "$MULTIMODAL_GPUS" \
        > "$SERVER_LOG" 2>&1 &
else
    # Run in current environment
    PYTHONUNBUFFERED=1 python scripts/start_server.py \
        --model "$MODEL" \
        --port "$PORT" \
        --total-gpus "$TOTAL_GPUS" \
        --text-gpus "$TEXT_GPUS" \
        --multimodal-gpus "$MULTIMODAL_GPUS" \
        > "$SERVER_LOG" 2>&1 &
fi

SERVER_PID=$!
log "Server started with PID: $SERVER_PID"

# Wait for server to be ready
if ! wait_for_server "$PORT" "$TIMEOUT"; then
    log_error "Server failed to start. Check log: $SERVER_LOG"
    echo ""
    echo "=== Server Log (last 50 lines) ==="
    tail -50 "$SERVER_LOG" 2>/dev/null || true
    exit 1
fi

log "Server is ready!"

###############################################################################
# Step 3: Run vLLM Benchmark
###############################################################################
log ""
log "Step 3: Running vLLM benchmark..."
if [ -n "$BENCH_ENV" ]; then
    log "Using conda environment: $BENCH_ENV"
fi
log "Benchmark log: $BENCH_LOG"

# Build benchmark command based on dataset type
# Note: newer vllm uses --backend, older versions use --endpoint-type
# We use --backend which works with latest vllm
BENCH_CMD="vllm bench serve \
    --model $MODEL \
    --backend openai-chat \
    --endpoint /v1/chat/completions \
    --port $PORT \
    --num-prompts $NUM_PROMPTS \
    --save-result \
    --result-dir $RESULT_DIR \
    --result-filename elasticmm_bench_${TIMESTAMP}.json"

# Add request rate if not infinite
if [ "$REQUEST_RATE" != "inf" ]; then
    BENCH_CMD="$BENCH_CMD --request-rate $REQUEST_RATE"
fi

# Add dataset-specific options
case "$DATASET" in
    random)
        BENCH_CMD="$BENCH_CMD \
            --dataset-name random \
            --random-input-len $INPUT_LEN \
            --random-output-len $OUTPUT_LEN"
        ;;
    sharegpt)
        BENCH_CMD="$BENCH_CMD \
            --dataset-name sharegpt \
            --sharegpt-output-len $OUTPUT_LEN"
        if [ -n "${DATASET_PATH:-}" ]; then
            BENCH_CMD="$BENCH_CMD --dataset-path $DATASET_PATH"
        fi
        ;;
    hf)
        BENCH_CMD="$BENCH_CMD \
            --dataset-name hf \
            --dataset-path $DATASET_PATH \
            --hf-split $HF_SPLIT"
        # Add subset only if specified
        if [ -n "$HF_SUBSET" ]; then
            BENCH_CMD="$BENCH_CMD --hf-subset $HF_SUBSET"
        fi
        ;;
    *)
        log_error "Unknown dataset: $DATASET"
        exit 1
        ;;
esac

log "Running: $BENCH_CMD"
echo ""

# Run benchmark in specified environment
if [ -n "$BENCH_ENV" ]; then
    # Run in specified conda environment
    if conda run -n "$BENCH_ENV" --no-capture-output bash -c "$BENCH_CMD" 2>&1 | tee "$BENCH_LOG"; then
        log ""
        log "Benchmark completed successfully!"
    else
        BENCH_EXIT_CODE=$?
        log_error "Benchmark failed with exit code: $BENCH_EXIT_CODE"
        log "Check benchmark log: $BENCH_LOG"
    fi
else
    # Run in current environment
    if eval "$BENCH_CMD" 2>&1 | tee "$BENCH_LOG"; then
        log ""
        log "Benchmark completed successfully!"
    else
        BENCH_EXIT_CODE=$?
        log_error "Benchmark failed with exit code: $BENCH_EXIT_CODE"
        log "Check benchmark log: $BENCH_LOG"
    fi
fi

###############################################################################
# Step 4: Show Results Summary
###############################################################################
log ""
log "========================================"
log "Benchmark Results Summary"
log "========================================"

RESULT_FILE="$RESULT_DIR/elasticmm_bench_${TIMESTAMP}.json"
if [ -f "$RESULT_FILE" ]; then
    log "Results saved to: $RESULT_FILE"
    echo ""
    echo "Key Metrics:"
    echo "------------"

    # Parse JSON and show key metrics (requires jq or python)
    if command -v jq &> /dev/null; then
        jq -r '
            "Completed Requests: \(.completed // "N/A")",
            "Failed Requests:    \(.failed // "N/A")",
            "Duration (s):       \(.duration // "N/A" | if type == "number" then (. * 100 | round / 100) else . end)",
            "Request Throughput: \(.request_throughput // "N/A" | if type == "number" then (. * 100 | round / 100) else . end) req/s",
            "Output Throughput:  \(.output_throughput // "N/A" | if type == "number" then (. * 100 | round / 100) else . end) tok/s",
            "Mean TTFT (ms):     \(.mean_ttft_ms // "N/A" | if type == "number" then (. * 100 | round / 100) else . end)",
            "Mean TPOT (ms):     \(.mean_tpot_ms // "N/A" | if type == "number" then (. * 100 | round / 100) else . end)",
            "P99 TTFT (ms):      \(.p99_ttft_ms // "N/A" | if type == "number" then (. * 100 | round / 100) else . end)",
            "P99 TPOT (ms):      \(.p99_tpot_ms // "N/A" | if type == "number" then (. * 100 | round / 100) else . end)"
        ' "$RESULT_FILE" 2>/dev/null || cat "$RESULT_FILE"
    elif command -v python3 &> /dev/null; then
        python3 -c "
import json
import sys
try:
    with open('$RESULT_FILE') as f:
        data = json.load(f)
    print(f'Completed Requests: {data.get(\"completed\", \"N/A\")}')
    print(f'Failed Requests:    {data.get(\"failed\", \"N/A\")}')
    print(f'Duration (s):       {data.get(\"duration\", \"N/A\"):.2f}' if isinstance(data.get('duration'), (int, float)) else f'Duration (s):       {data.get(\"duration\", \"N/A\")}')
    print(f'Request Throughput: {data.get(\"request_throughput\", \"N/A\"):.2f} req/s' if isinstance(data.get('request_throughput'), (int, float)) else f'Request Throughput: {data.get(\"request_throughput\", \"N/A\")}')
    print(f'Output Throughput:  {data.get(\"output_throughput\", \"N/A\"):.2f} tok/s' if isinstance(data.get('output_throughput'), (int, float)) else f'Output Throughput:  {data.get(\"output_throughput\", \"N/A\")}')
    print(f'Mean TTFT (ms):     {data.get(\"mean_ttft_ms\", \"N/A\"):.2f}' if isinstance(data.get('mean_ttft_ms'), (int, float)) else f'Mean TTFT (ms):     {data.get(\"mean_ttft_ms\", \"N/A\")}')
    print(f'Mean TPOT (ms):     {data.get(\"mean_tpot_ms\", \"N/A\"):.2f}' if isinstance(data.get('mean_tpot_ms'), (int, float)) else f'Mean TPOT (ms):     {data.get(\"mean_tpot_ms\", \"N/A\")}')
except Exception as e:
    print(f'Error parsing results: {e}')
    sys.exit(1)
" 2>/dev/null || cat "$RESULT_FILE"
    else
        cat "$RESULT_FILE"
    fi
else
    log "Warning: Result file not found: $RESULT_FILE"
fi

log ""
log "========================================"
log "Logs:"
log "  Server:    $SERVER_LOG"
log "  Benchmark: $BENCH_LOG"
log "  Results:   $RESULT_DIR/"
log "========================================"
log "Benchmark complete!"
