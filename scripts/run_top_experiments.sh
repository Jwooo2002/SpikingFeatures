#!/bin/bash
# ==============================================================================
# run_top_experiments.sh
#  ./run_vgg16_top2.sh
# ArtFID 랭킹 결과 기반 4개 실험 (2-GPU 병렬)
#
# 실험 목록:
#   1. resnet50         | ch_002       | thresh 1.0
#   2. efficientnet_b0  | ch_003       | thresh 1.5
#   3. mobilenetv3      | ch_002       | thresh 1.5
#   4. efficientnet_b0  | ch_002,003   | thresh 1.5 (top-2)
#
# Usage:
#   chmod +x run_top_experiments.sh
#   ./run_top_experiments.sh
# ==============================================================================

GPU_IDS=(0 1)
DATA_DIR="./preprocess/celebA_grayscale"
LABEL="./label.txt"
TEST_DIR="./retinaface/data/eval"
OUTPUT_ROOT="./experiments"

# 포맷: "이름|model|channels|T|thresh|tau|shift|noise|epoch|lr|batch|network"
EXPERIMENTS=(
    "resnet50_ch002|resnet50|2|8|1.0|2.0|5|0.01|300|1e-3|160|mobile0.25"
    "effnet_ch003|efficientnet_b0|3|8|1.5|2.0|5|0.01|300|1e-3|160|mobile0.25"
    "mobnet_ch002|mobilenetv3_large_100|2|8|1.5|2.0|5|0.01|300|1e-3|160|mobile0.25"
    "effnet_ch002_003|efficientnet_b0|2,3|8|1.5|2.0|5|0.01|300|1e-3|160|mobile0.25"
)

# ======================== 실행 로직 ========================
TOTAL=${#EXPERIMENTS[@]}
NUM_GPUS=${#GPU_IDS[@]}

LOG_DIR="${OUTPUT_ROOT}/logs"
mkdir -p "$LOG_DIR"

# GPU 세마포어
FIFO=$(mktemp -u)
mkfifo "$FIFO"
exec 3<>"$FIFO"
rm "$FIFO"

for gpu in "${GPU_IDS[@]}"; do
    echo "$gpu" >&3
done

echo "============================================================"
echo "  Top-Channel Experiments (2-GPU Parallel)"
echo "============================================================"
echo "  Experiments : ${TOTAL}"
echo "  GPUs        : ${GPU_IDS[*]}"
echo "  Output root : ${OUTPUT_ROOT}"
echo "============================================================"
echo ""

RESULT_DIR=$(mktemp -d)

run_one_experiment() {
    local EXP_NUM=$1
    local EXP_STR=$2
    local GPU_ID=$3

    IFS='|' read -r NAME MODEL CHANNELS T THRESH TAU SHIFT NOISE EPOCH LR BATCH NETWORK <<< "$EXP_STR"
    WORK_DIR="${OUTPUT_ROOT}/${NAME}"

    echo "[GPU $GPU_ID] [$EXP_NUM/$TOTAL] 시작: $NAME (model=$MODEL, ch=$CHANNELS)"

    # 이미 완료된 실험 스킵
    if [ -f "$WORK_DIR/results/detection_results.txt" ]; then
        echo "[GPU $GPU_ID] $NAME - SKIPPED (이미 완료됨)"
        echo "skip" > "$RESULT_DIR/$EXP_NUM"
        return
    fi

    local EXP_LOG="$LOG_DIR/${NAME}.log"
    local START_TIME=$(date +%s)

    if CUDA_VISIBLE_DEVICES=$GPU_ID python3 run_pipeline.py \
        --model        "$MODEL" \
        --data_dir     "$DATA_DIR" \
        --label        "$LABEL" \
        --test_dir     "$TEST_DIR" \
        --channels     "$CHANNELS" \
        --T            "$T" \
        --thresh       "$THRESH" \
        --tau          "$TAU" \
        --shift        "$SHIFT" \
        --noise        "$NOISE" \
        --max_epoch    "$EPOCH" \
        --lr           "$LR" \
        --train_batch_size "$BATCH" \
        --network      "$NETWORK" \
        --gpu_id       0 \
        --work_dir     "$WORK_DIR" \
        --weights_dir  "./weights/exp/${NAME}" \
        --wandb_run_name "$NAME" \
        > "$EXP_LOG" 2>&1; then

        local END_TIME=$(date +%s)
        local ELAPSED=$(( END_TIME - START_TIME ))
        echo "[GPU $GPU_ID] $NAME - OK (${ELAPSED}s)"
        echo "ok" > "$RESULT_DIR/$EXP_NUM"
    else
        local END_TIME=$(date +%s)
        local ELAPSED=$(( END_TIME - START_TIME ))
        echo "[GPU $GPU_ID] $NAME - FAIL (${ELAPSED}s) -> $EXP_LOG"
        echo "fail" > "$RESULT_DIR/$EXP_NUM"
    fi
}

# 병렬 실행
PIDS=()
for i in "${!EXPERIMENTS[@]}"; do
    EXP_NUM=$((i + 1))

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
ok=0; fail=0; skip=0
for f in "$RESULT_DIR"/*; do
    [ -f "$f" ] || continue
    case $(cat "$f") in
        ok)   ok=$((ok+1)) ;;
        fail) fail=$((fail+1)) ;;
        skip) skip=$((skip+1)) ;;
    esac
done
rm -rf "$RESULT_DIR"

echo ""
echo "============================================================"
echo "  완료: $ok  실패: $fail  스킵: $skip"
echo "  로그: $LOG_DIR/"
echo "============================================================"
