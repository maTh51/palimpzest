#!/bin/bash
set -e

# =============================================================================
# Axia (2x NVIDIA H200) All-Policies Suite D — Cost-Constrained Policies:
#   Uses VLLM_API_PRICING=1 (Llama-3.3-70B = $0.88/1M in/out, gpt-oss-120b = $1.50/1M in, $3.00/1M out)
#   1. MinCostAtFixedQuality (CUAD Q>0.70; BioDex Q>0.25) with ES_FUTILITY_TIEBREAK=cost
#   2. MaxQualityAtFixedCost (CUAD max_cost=$0.70; BioDex max_cost=$0.85) with ES_FUTILITY_TIEBREAK=cost
# =============================================================================

export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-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}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_USE_V1=0
export OPENAI_API_KEY="local-vllm"
export DISABLE_CACHE=1
export DISABLE_MID_EXECUTION_PRUNING=1
export TIMEOUT_MODE=none
export VLLM_API_PRICING=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR/../src:$ROOT_DIR/patched_src:$PYTHONPATH"

SCRATCH_ROOT="/scratch/hpc4ai/amarante_abacus_es"
LOG_DIR="$ROOT_DIR/var/logs"
OUTPUT_DIR="${POLYAXON_OUTPUT_DIR:-$ROOT_DIR/outputs}"

mkdir -p "$LOG_DIR" "$ROOT_DIR/opt-profiling-data" "$SCRATCH_ROOT/opt-profiling-data" "$SCRATCH_ROOT/logs" "$OUTPUT_DIR/opt-profiling-data"
cp -rn "$SCRATCH_ROOT/opt-profiling-data/"* "$ROOT_DIR/opt-profiling-data/" 2>/dev/null || true

python -c '
import os, palimpzest as pz
assert os.getenv("VLLM_API_PRICING") == "1"
m0 = pz.Model("Qwen2.5-14B-GPU0", api_base="http://localhost:8005/v1")
m1 = pz.Model("Qwen2.5-14B-GPU1", api_base="http://localhost:8006/v1")
assert m0.get_usd_per_output_token() > 0 and m1.get_usd_per_output_token() > m0.get_usd_per_output_token()
print(f"[VERIFY] VLLM_API_PRICING active: 70B=${m0.get_usd_per_output_token()*1e6:.2f}/1M, 120B=${m1.get_usd_per_output_token()*1e6:.2f}/1M")
'

find_model_path() {
    local target_rel=$1 fallback=$2
    for prefix in "/scratch/hpc4ai/models" "/mnt/scratch/hpc4ai/models" "/mnt/scratch/global/models" "/scratch/models"; do
        [ -d "$prefix/$target_rel" ] && echo "$prefix/$target_rel" && return 0
    done
    echo "$fallback"
}

MODEL_70B_PATH=$(find_model_path "llama/Llama-3.3-70B-Instruct" "meta-llama/Llama-3.3-70B-Instruct")
MODEL_120B_PATH=$(find_model_path "openai/gpt-oss-120b" "openai/gpt-oss-120b")

export EMBEDDING_PORT=8010
export MODEL1_PORT=8005
export MODEL2_PORT=8006

wait_for_ready() {
    local port=$1 name=$2 tries=${3:-240} pid=${4:-} log_file=$5
    for ((i = 1; i <= tries; i++)); do
        if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
            [ -f "$log_file" ] && tail -n 50 "$log_file"
            return 1
        fi
        if curl -sf "http://localhost:${port}/health" >/dev/null 2>&1; then
            echo "[SUCCESS] $name ready on port $port after $((i * 5))s"
            return 0
        fi
        sleep 5
    done
    return 1
}

PID_EMB="" ; PID_M1="" ; PID_M2=""
stop_all_vllm() {
    kill -9 $PID_EMB $PID_M1 $PID_M2 2>/dev/null || true
    pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
    fuser -k ${EMBEDDING_PORT}/tcp ${MODEL1_PORT}/tcp ${MODEL2_PORT}/tcp 2>/dev/null || true
    sleep 2
}
trap stop_all_vllm EXIT INT TERM

CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model nomic-ai/nomic-embed-text-v1 --port "$EMBEDDING_PORT" \
    --trust-remote-code --gpu-memory-utilization 0.04 --max-model-len 2048 --enforce-eager \
    > "$LOG_DIR/vllm_embed_${EMBEDDING_PORT}.log" 2>&1 &
PID_EMB=$!
wait_for_ready "$EMBEDDING_PORT" "Nomic-Embed" 90 "$PID_EMB" "$LOG_DIR/vllm_embed_${EMBEDDING_PORT}.log"

CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_70B_PATH" --port "$MODEL1_PORT" --dtype bfloat16 \
    --served-model-name "Qwen2.5-14B-GPU0" "Qwen2.5-14B-GPU1" "meta-llama/Llama-3.3-70B-Instruct" \
    --max-model-len 32768 --gpu-memory-utilization 0.52 --tensor-parallel-size 2 \
    --max-num-seqs 64 --enforce-eager --trust-remote-code \
    > "$LOG_DIR/vllm_m1_${MODEL1_PORT}.log" 2>&1 &
PID_M1=$!
wait_for_ready "$MODEL1_PORT" "Llama-3.3-70B" 240 "$PID_M1" "$LOG_DIR/vllm_m1_${MODEL1_PORT}.log"

CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_120B_PATH" --port "$MODEL2_PORT" \
    --served-model-name "Qwen2.5-14B-GPU1" "openai/gpt-oss-120b" \
    --max-model-len 32768 --gpu-memory-utilization 0.35 --tensor-parallel-size 2 \
    --max-num-seqs 64 --enforce-eager --trust-remote-code \
    > "$LOG_DIR/vllm_m2_${MODEL2_PORT}.log" 2>&1 &
PID_M2=$!
wait_for_ready "$MODEL2_PORT" "gpt-oss-120b" 180 "$PID_M2" "$LOG_DIR/vllm_m2_${MODEL2_PORT}.log"

if [ ! -d "cuad-data" ]; then
    for cand in "/scratch/hpc4ai/palimpzest/otimizacao-abacus/palimpzest/abacus-research/cuad-data" "/mnt/scratch/global/palimpzest/abacus-research/cuad-data" "/app/abacus-research/cuad-data"; do
        [ -d "$cand" ] && ln -s "$cand" cuad-data && break
    done
    [ ! -d "cuad-data" ] && python setup_cuad_data.py
fi
if [ -d "$SCRATCH_ROOT/.chroma-biodex" ]; then
    rm -rf .chroma-biodex && ln -s "$SCRATCH_ROOT/.chroma-biodex" .chroma-biodex
else
    export BIODEX_CHROMA_DIR="$SCRATCH_ROOT/.chroma-biodex"
    python morfeu/build_biodex_index.py
    rm -rf .chroma-biodex && ln -s "$SCRATCH_ROOT/.chroma-biodex" .chroma-biodex
fi

sync_exp() {
    local exp=$1
    cp -f opt-profiling-data/${exp}* "$SCRATCH_ROOT/opt-profiling-data/" 2>/dev/null || true
    cp -f opt-profiling-data/${exp}* "$OUTPUT_DIR/opt-profiling-data/" 2>/dev/null || true
    cp -f "$LOG_DIR/${exp}.log" "$SCRATCH_ROOT/logs/" 2>/dev/null || true
}

run_cuad_cost() {
    local exp=$1 budget=$2 val=$3 test_n=$4 seed=$5 es_on=$6 tb=$7 policy=$8 extra=$9
    if [ -f "opt-profiling-data/${exp}-metrics.json" ] && [ -z "$FORCE" ]; then
        echo "[SKIP] $exp already completed"; sync_exp "$exp"; return 0
    fi
    unset SAMPLE_TIMEOUT QUALITY_PRUNE_RHO CUAD_DONT_USE_PRIORS
    export VLLM_API_PRICING=1 TIMEOUT_MODE=none CUAD_TEST_SAMPLES="$test_n" CUAD_MAX_WORKERS=8
    export EARLY_STOP="$es_on" ES_MODE="both" ES_SIGMA_MODE="paired" ES_MIN_UPDATES=1 ES_N_MIN=4 ES_FUTILITY_GAMMA=0.5 ES_Z=1.645
    export ES_FUTILITY_TIEBREAK="$tb" ES_TIEBREAK_BAND="se_future"
    export MAB_TRAJECTORY_LOG="opt-profiling-data/${exp}-trajectory.jsonl"
    rm -f "$MAB_TRAJECTORY_LOG"
    echo "=== [AXIA COST-POLICY CUAD] $exp ($policy $extra, ES=$es_on, tb=$tb) ==="
    set +e
    python cuad-demo.py --k 5 --j 2 --sample-budget "$budget" --seed "$seed" \
        --val-examples "$val" --num-contracts "$test_n" \
        --priors-file cuad-priors.json --priors-mode default \
        --policy "$policy" $extra --optimizer-strategy pareto \
        --exp-name "$exp" --model1-port "$MODEL1_PORT" --model2-port "$MODEL2_PORT" \
        --progress 2>&1 | tee "$LOG_DIR/${exp}.log"
    set -e
    sync_exp "$exp"
}

run_biodex_cost() {
    local exp=$1 budget=$2 val=$3 test_n=$4 seed=$5 es_on=$6 tb=$7 policy=$8 extra=$9
    if [ -f "opt-profiling-data/${exp}-metrics.json" ] && [ -z "$FORCE" ]; then
        echo "[SKIP] $exp already completed"; sync_exp "$exp"; return 0
    fi
    unset SAMPLE_TIMEOUT QUALITY_PRUNE_RHO BIODEX_DONT_USE_PRIORS
    export VLLM_API_PRICING=1 TIMEOUT_MODE=none BIODEX_TEST_SAMPLES="$test_n" BIODEX_MAX_WORKERS=8
    export EARLY_STOP="$es_on" ES_MODE="both" ES_SIGMA_MODE="paired" ES_MIN_UPDATES=1 ES_N_MIN=4 ES_FUTILITY_GAMMA=0.5 ES_Z=1.645
    export ES_FUTILITY_TIEBREAK="$tb" ES_TIEBREAK_BAND="se_future"
    export MAB_TRAJECTORY_LOG="opt-profiling-data/${exp}-trajectory.jsonl"
    rm -f "$MAB_TRAJECTORY_LOG"
    echo "=== [AXIA COST-POLICY BIODEX] $exp ($policy $extra, ES=$es_on, tb=$tb) ==="
    set +e
    python biodex-demo.py --k 5 --j 2 --sample-budget "$budget" --seed "$seed" \
        --val-examples "$val" \
        --priors-file biodex-priors.json --priors-mode default \
        --policy "$policy" $extra \
        --exp-name "$exp" --model1-port "$MODEL1_PORT" --model2-port "$MODEL2_PORT" \
        --progress 2>&1 | tee "$LOG_DIR/${exp}.log"
    set -e
    sync_exp "$exp"
}

# 1. MinCostAtFixedQuality (CUAD Q>0.70, BioDex Q>0.25)
run_cuad_cost   "axia-pol-mincost-cuad-s0-paired-tb"     60 15  50 0 1 cost mincostatfixedquality "--quality 0.70"
run_cuad_cost   "axia-pol-mincost-cuad-s0-baseline"      60 15  50 0 0 none mincostatfixedquality "--quality 0.70"
run_biodex_cost "axia-pol-mincost-biodex-s0-paired-tb"  150 15 100 0 1 cost mincostatfixedquality "--quality 0.25"
run_biodex_cost "axia-pol-mincost-biodex-s0-baseline"   150 15 100 0 0 none mincostatfixedquality "--quality 0.25"

# 2. MaxQualityAtFixedCost (CUAD max_cost=$0.70, BioDex max_cost=$0.85)
run_cuad_cost   "axia-pol-maxqcost-cuad-s0-paired-tb"    60 15  50 0 1 cost maxqualityatfixedcost "--cost-budget 0.70"
run_cuad_cost   "axia-pol-maxqcost-cuad-s0-baseline"     60 15  50 0 0 none maxqualityatfixedcost "--cost-budget 0.70"
run_biodex_cost "axia-pol-maxqcost-biodex-s0-paired-tb" 150 15 100 0 1 cost maxqualityatfixedcost "--cost-budget 0.85"
run_biodex_cost "axia-pol-maxqcost-biodex-s0-baseline"  150 15 100 0 0 none maxqualityatfixedcost "--cost-budget 0.85"

echo "[AXIA COST-POLICIES SUITE D] All experiments completed!"
