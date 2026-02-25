#!/bin/bash
# ==============================================================================
# run_overlay_ranking_v3.sh
#
# 기존(overlay_ranking_all_2.csv) 대비 새 파라미터 탐색:
#   - T: 4, 16   (기존 T=8 제외)
#   - tau: 1.0, 4.0 (기존 tau=2.0 제외)
#   - thresh: 0.5, 1.0 (기존 1.5 제외, 핵심 범위만)
#   - 5개 모델 × LIF
#   → 5 × 2 × 2 × 2 = 40 combos
#
# 주요 변경점 vs run_overlay_ranking.sh:
#   1. overlay 파일 삭제하지 않고 HDD에 보존
#   2. spike 파일은 ArtFID 완료 후 즉시 삭제 (용량 절약)
#   3. CSV명 고유화: overlay_ranking_v3_20260219.csv
#   4. 실패해도 계속 진행 (continue) - 기존과 동일
#
# Usage:
#   chmod +x run_overlay_ranking_v3.sh
#   CUDA_VISIBLE_DEVICES=0 ./run_overlay_ranking_v3.sh
# ==============================================================================

set -euo pipefail
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"

# ======================== 파라미터 설정 ========================
# 이미 테스트된 조합 (overlay_ranking_all_2.csv):
#   T=8, tau=2.0, thresh=0.5/1.0/1.5, 5 models, LIF
# 새로 탐색할 조합:
MODELS=("resnet50" "vgg16_bn" "efficientnet_b0" "convnext_tiny" "mobilenetv3_large_100")
NODES=("LIF")
TS=(4 16)          # T=8은 기존 CSV에 존재 → 제외
THRESHOLDS=(0.5 1.0)  # 1.5는 기존 CSV에 존재, 핵심 범위만 유지
TAUS=(1.5 4.0)     # tau=2.0은 기존 CSV에 존재 → 제외 / tau>1.0 조건 준수

GPU_ID=0
SHIFT=5
STEEPNESS=5.0
NOISE=0.01
K=5
DEVICE="cpu"
export CUDA_VISIBLE_DEVICES=""

# ======================== 경로 설정 ========================
# 입력 경로
CNT_DIR="${BASE_DIR}/StyleID/data_SNN_2/cnt"
STY_DIR="${BASE_DIR}/StyleID/data_SNN_2/sty"

# 중간/결과 저장: HDD (무거운 데이터는 SSD 금지)
HDD_ROOT="/mnt/sda2/data/deepfeature/2026-02-19/overlay_ranking_v3"
SPIKE_WORK="${HDD_ROOT}/_spikes"   # spike 임시 저장 (combo 완료 후 삭제)
OVERLAY_ROOT="${HDD_ROOT}/overlay" # overlay 결과 보존

# CSV 출력
CSV_DIR="${BASE_DIR}/StyleID/evaluation/csv"
OUTPUT_CSV="${CSV_DIR}/overlay_ranking_v3_20260219.csv"

# ArtFID 내부 임시 디렉토리
TMP_TAR="${HDD_ROOT}/_tmp_tar"
TMP_CNT="${HDD_ROOT}/_tmp_cnt"

PREPROCESS_DIR="${BASE_DIR}/preprocess"
EVAL_DIR="${BASE_DIR}/evaluation"

# HDD 마운트 확인
if [ ! -d "/mnt/sda2" ]; then
  echo "[ERROR] HDD가 마운트되지 않았습니다: /mnt/sda2"
  exit 1
fi

mkdir -p "$SPIKE_WORK" "$OVERLAY_ROOT" "$CSV_DIR" "$TMP_TAR" "$TMP_CNT"

# ======================== 총 조합 수 계산 ========================
TOTAL=0
for model in "${MODELS[@]}"; do
  for node in "${NODES[@]}"; do
    for t in "${TS[@]}"; do
      for thresh in "${THRESHOLDS[@]}"; do
        for tau in "${TAUS[@]}"; do
          TOTAL=$((TOTAL + 1))
        done
      done
    done
  done
done

IDX=0
OK=0
FAIL=0

echo "============================================================"
echo "  run_overlay_ranking_v3.sh 시작"
echo "  총 조합: $TOTAL"
echo "  Overlay 보존 경로: $OVERLAY_ROOT"
echo "  CSV 출력: $OUTPUT_CSV"
echo "============================================================"

# ======================== 실행 루프 ========================
for model in "${MODELS[@]}"; do
  for node in "${NODES[@]}"; do
    for t in "${TS[@]}"; do
      for thresh in "${THRESHOLDS[@]}"; do
        for tau in "${TAUS[@]}"; do
          IDX=$((IDX + 1))
          COMBO="${model}_${node}_T${t}_thresh${thresh}_tau${tau}"
          SPIKE_DIR="${SPIKE_WORK}/${COMBO}"
          OVERLAY_DIR="${OVERLAY_ROOT}/${COMBO}"

          echo ""
          echo "============================================================"
          echo "  [$IDX/$TOTAL] $COMBO"
          echo "============================================================"

          mkdir -p "$SPIKE_DIR" "$OVERLAY_DIR"

          # ---------- Step 1a: spikeB ----------
          echo "[1a] spikeB 추출..."
          if ! python3 "${PREPROCESS_DIR}/infer_spike.py" \
              --model "$model" \
              --node "$node" \
              --T "$t" \
              --thresh "$thresh" \
              --tau "$tau" \
              --gpu_id "$GPU_ID" \
              --data_dir "$CNT_DIR" \
              --out_dir "$SPIKE_DIR" \
              --no_spike_white; then
            echo "[FAIL] spikeB 실패: $COMBO"
            FAIL=$((FAIL + 1))
            continue
          fi

          # ---------- Step 1b: spikeW ----------
          echo "[1b] spikeW 추출..."
          if ! python3 "${PREPROCESS_DIR}/infer_spike.py" \
              --model "$model" \
              --node "$node" \
              --T "$t" \
              --thresh "$thresh" \
              --tau "$tau" \
              --gpu_id "$GPU_ID" \
              --data_dir "$CNT_DIR" \
              --out_dir "$SPIKE_DIR"; then
            echo "[FAIL] spikeW 실패: $COMBO"
            FAIL=$((FAIL + 1))
            continue
          fi

          # ---------- Step 2: Overlay ----------
          DIR_B="${SPIKE_DIR}/${COMBO}_spikeB"
          DIR_W="${SPIKE_DIR}/${COMBO}_spikeW"

          echo "[2] Overlay 생성 → $OVERLAY_DIR"
          if ! python3 "${PREPROCESS_DIR}/overlay_spike.py" \
              --dir_b "$DIR_B" \
              --dir_w "$DIR_W" \
              --output "$OVERLAY_DIR" \
              --shift "$SHIFT" \
              --steepness "$STEEPNESS" \
              --noise "$NOISE" \
              --workers 4; then
            echo "[FAIL] Overlay 실패: $COMBO"
            FAIL=$((FAIL + 1))
            rm -rf "$SPIKE_DIR"
            continue
          fi

          # ---------- Step 3: ArtFID 랭킹 ----------
          echo "[3] ArtFID 채널 랭킹..."
          if ! python3 "${EVAL_DIR}/eval_arfid_overlay.py" \
              --overlay_dir "$OVERLAY_DIR" \
              --sty "$STY_DIR" \
              --cnt "$CNT_DIR" \
              --k "$K" \
              --device "$DEVICE" \
              --tar_tmp "$TMP_TAR" \
              --cnt_tmp "$TMP_CNT" \
              --tag "$COMBO" \
              --output_csv "$OUTPUT_CSV"; then
            echo "[FAIL] ArtFID 실패: $COMBO"
            FAIL=$((FAIL + 1))
            rm -rf "$SPIKE_DIR"
            continue
          fi

          # ---------- Step 4: Top-3 spike 선별 보존 ----------
          TOP3_SPIKE_DIR="${HDD_ROOT}/top3_spikes/${COMBO}"
          mkdir -p "${TOP3_SPIKE_DIR}/spikeB" "${TOP3_SPIKE_DIR}/spikeW"

          # CSV에서 이 COMBO의 Rank 1~3 채널명 파싱 (예: ch_037 ch_010 ch_045)
          export OUTPUT_CSV COMBO
          TOP3_CHANNELS=$(python3 - <<'PYEOF'
import sys, csv, os
csv_path = os.environ["OUTPUT_CSV"]
combo    = os.environ["COMBO"]
results  = []
with open(csv_path, newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        if row["Model"].strip() == combo and int(row["Rank"]) <= 3:
            results.append((int(row["Rank"]), row["Channel"].strip()))
results.sort()
print(" ".join(ch for _, ch in results))
PYEOF
          )

          if [ -z "$TOP3_CHANNELS" ]; then
            echo "[WARN] Top-3 채널 파싱 실패 → spike 전체 삭제"
          else
            echo "[4] Top-3 spike 보존: $TOP3_CHANNELS"
            for CH in $TOP3_CHANNELS; do
              # spikeB: DIR_B 안의 *_ch_XXX.png (ch_037 → _ch_037.)
              find "$DIR_B" -name "*_${CH}.png" -exec cp {} "${TOP3_SPIKE_DIR}/spikeB/" \;
              # spikeW
              find "$DIR_W" -name "*_${CH}.png" -exec cp {} "${TOP3_SPIKE_DIR}/spikeW/" \;
            done
          fi

          # spike 전체 정리 (top-3는 이미 별도 경로에 복사됨)
          rm -rf "$SPIKE_DIR"

          echo "[OK] $COMBO 완료 → overlay + top3 spike 보존됨"
          OK=$((OK + 1))

        done
      done
    done
  done
done

# ======================== 임시 파일 정리 ========================
rm -rf "$TMP_TAR" "$TMP_CNT"

echo ""
echo "============================================================"
echo "  완료: $OK / $TOTAL  실패: $FAIL"
echo "  Overlay 저장 위치: $OVERLAY_ROOT"
echo "  CSV 저장 위치: $OUTPUT_CSV"
echo "============================================================"
