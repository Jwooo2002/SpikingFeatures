#!/bin/bash
# ==============================================================================
# Multi-Experiment Runner for run_pipeline.py (Multi-GPU Parallel)
#
# 남는 GPU에 자동으로 실험을 할당하여 병렬 실행합니다.
#
# Usage:
#   chmod +x scripts/run_full_pipeline.sh
#   ./scripts/run_full_pipeline.sh          # 전체 실험 병렬 실행
#   ./scripts/run_full_pipeline.sh 2 4      # 실험 2, 4만 실행
# ==============================================================================

# ======================== 공통 설정 ========================
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

GPU_IDS=(0 1)
SEED=42
DATA_DIR="$PROJECT_DIR/data/celebA_grayscale"
LABEL="$PROJECT_DIR/data/label.txt"
TEST_DIR="$PROJECT_DIR/data/eval"
OUTPUT_ROOT="/mnt/sda2/data/deepfeature/$(date +%Y-%m-%d)"

# ======================== 실험 정의 ========================
# 형식: "이름|채널|T|thresh|tau|shift|noise|epoch|lr|batch|network|skip|weights_override|no_landmarks|model_name|spike_mode"
#   skip             : 스킵할 단계 (공백 구분, 없으면 none)
#   weights_override : 기존 weight 경로 지정 (없으면 none)
#   no_landmarks     : 랜드마크 미표시 (yes/no)
#   model_name       : timm 모델명 (없으면 vgg16_bn)
#   spike_mode       : overlay / spikeB / spikeW (없으면 overlay)

EXPERIMENTS=(
    "mobnet_T8_ch8|8|8|1.5|2.0|5|0.01|300|1e-3|160|mobile0.25|none|none|yes|mobilenetv3_large_100|overlay"
    "effnet_T16_ch2|2|16|1.0|4.0|5|0.01|300|1e-3|160|mobile0.25|none|none|yes|efficientnet_b0|overlay"
    "effnet_T4_ch3|3|4|1.0|4.0|5|0.01|300|1e-3|160|mobile0.25|none|none|yes|efficientnet_b0|overlay"
    "convnext_T8_ch62|62|8|0.5|2.0|5|0.01|300|1e-3|160|mobile0.25|none|none|yes|convnext_tiny|overlay"
)

# ======================== 실행 로직 ========================
TOTAL=${#EXPERIMENTS[@]}
NUM_GPUS=${#GPU_IDS[@]}
SELECTED=("$@")

LOG_DIR="${OUTPUT_ROOT}/logs"
mkdir -p "$LOG_DIR"

# GPU 세마포어: FIFO에 GPU ID를 넣어두고, 실험이 하나 꺼내서 사용 후 반납
FIFO=$(mktemp -u)
mkfifo "$FIFO"
exec 3<>"$FIFO"
rm "$FIFO"

for gpu in "${GPU_IDS[@]}"; do
    echo "$gpu" >&3
done

echo "============================================================"
echo "  Multi-Experiment Runner (Parallel)"
echo "============================================================"
echo "  Total experiments : $TOTAL"
echo "  GPUs              : ${GPU_IDS[*]} ($NUM_GPUS GPUs)"
echo "  Seed              : $SEED"
echo "  Output root       : $OUTPUT_ROOT"
if [ ${#SELECTED[@]} -gt 0 ]; then
    echo "  Running only      : ${SELECTED[*]}"
fi
echo "============================================================"
echo ""

RESULT_DIR=$(mktemp -d)

run_one_experiment() {
    local EXP_NUM=$1
    local EXP_STR=$2
    local GPU_ID=$3

    IFS='|' read -r NAME CHANNELS T THRESH TAU SHIFT NOISE EPOCH LR BATCH NETWORK SKIP WEIGHTS_OVERRIDE NO_LANDMARKS MODEL_NAME SPIKE_MODE <<< "$EXP_STR"
    WORK_DIR="${OUTPUT_ROOT}/${NAME}"

    echo "[GPU $GPU_ID] Starting experiment $EXP_NUM: $NAME"

    # 이미 완료된 실험 스킵
    if [ -f "$WORK_DIR/results/detection_results.txt" ]; then
        echo "[GPU $GPU_ID] $NAME - SKIPPED (already completed)"
        echo "skip" > "$RESULT_DIR/$EXP_NUM"
        return
    fi

    SKIP_ARGS=""
    if [ "${SKIP:-none}" != "none" ]; then
        SKIP_ARGS="--skip $SKIP"
    fi

    WEIGHTS_DIR_ARG="$PROJECT_DIR/weights/exp/${NAME}"
    if [ -n "${WEIGHTS_OVERRIDE:-}" ] && [ "$WEIGHTS_OVERRIDE" != "none" ]; then
        WEIGHTS_DIR_ARG="$WEIGHTS_OVERRIDE"
    fi

    NO_LANDMARKS_ARG=""
    if [ "${NO_LANDMARKS:-no}" = "yes" ]; then
        NO_LANDMARKS_ARG="--no_landmarks"
    fi

    MODEL_ARG="--model ${MODEL_NAME:-vgg16_bn}"

    SPIKE_MODE_VAL="${SPIKE_MODE:-overlay}"
    if [ -z "$SPIKE_MODE_VAL" ] || [ "$SPIKE_MODE_VAL" = "none" ]; then
        SPIKE_MODE_VAL="overlay"
    fi
    SPIKE_MODE_ARG="--spike_mode $SPIKE_MODE_VAL"

    local EXP_LOG="$LOG_DIR/${NAME}.log"
    local START_TIME=$(date +%s)

    if CUDA_VISIBLE_DEVICES=$GPU_ID python "$PROJECT_DIR/run_pipeline.py" \
        --data_dir "$DATA_DIR" \
        --label "$LABEL" \
        --test_dir "$TEST_DIR" \
        --channels "$CHANNELS" \
        --T "$T" \
        --thresh "$THRESH" \
        --tau "$TAU" \
        --shift "$SHIFT" \
        --noise "$NOISE" \
        --max_epoch "$EPOCH" \
        --lr "$LR" \
        --train_batch_size "$BATCH" \
        --network "$NETWORK" \
        --gpu_id 0 \
        --seed "$SEED" \
        --work_dir "$WORK_DIR" \
        --weights_dir "$WEIGHTS_DIR_ARG" \
        --wandb_run_name "$NAME" \
        $MODEL_ARG \
        $SPIKE_MODE_ARG \
        $SKIP_ARGS \
        $NO_LANDMARKS_ARG \
        > "$EXP_LOG" 2>&1; then

        local END_TIME=$(date +%s)
        local ELAPSED=$(( END_TIME - START_TIME ))
        echo "[GPU $GPU_ID] $NAME - OK (${ELAPSED}s)"
        echo "ok" > "$RESULT_DIR/$EXP_NUM"
        python "$PROJECT_DIR/notify_notion.py" \
            --name "$NAME" --status done \
            --results_txt "$WORK_DIR/results/detection_results.txt" || true
    else
        local END_TIME=$(date +%s)
        local ELAPSED=$(( END_TIME - START_TIME ))
        echo "[GPU $GPU_ID] $NAME - FAIL (${ELAPSED}s) -> see $EXP_LOG"
        echo "fail" > "$RESULT_DIR/$EXP_NUM"
        python "$PROJECT_DIR/notify_notion.py" \
            --name "$NAME" --status failed || true
    fi
}

# 실험 병렬 실행
PIDS=()

for i in "${!EXPERIMENTS[@]}"; do
    EXP_NUM=$((i + 1))

    if [ ${#SELECTED[@]} -gt 0 ]; then
        MATCH=0
        for s in "${SELECTED[@]}"; do
            if [ "$s" -eq "$EXP_NUM" ] 2>/dev/null; then
                MATCH=1; break
            fi
        done
        [ "$MATCH" -eq 0 ] && continue
    fi

    read -u 3 GPU_ID

    (
        run_one_experiment "$EXP_NUM" "${EXPERIMENTS[$i]}" "$GPU_ID"
        echo "$GPU_ID" >&3
    ) &
    PIDS+=($!)
done

for pid in "${PIDS[@]}"; do
    wait "$pid"
done

exec 3>&-

# 결과 집계
run_count=0
fail_count=0
skip_count=0
for f in "$RESULT_DIR"/*; do
    [ -f "$f" ] || continue
    result=$(cat "$f")
    case "$result" in
        ok)   run_count=$((run_count + 1)) ;;
        fail) fail_count=$((fail_count + 1)) ;;
        skip) skip_count=$((skip_count + 1)) ;;
    esac
done
rm -rf "$RESULT_DIR"

echo ""
echo "============================================================"
echo "  All experiments done"
echo "  Completed: $run_count  Failed: $fail_count  Skipped: $skip_count"
echo "  Logs: $LOG_DIR/"
echo "============================================================"
