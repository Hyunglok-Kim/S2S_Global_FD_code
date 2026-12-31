#!/bin/bash
# Reproduces all results and figures of the paper.
#   export S2S_FD_DATA=/path/to/data     # inputs in $S2S_FD_DATA/raw (see data/README.md)
#   ./run_all.sh [all|pipeline|sensitivity|figures]      (default: all)
# Outputs: $S2S_FD_DATA/processed; figures: $S2S_FD_FIG_OUT (default <repo>/figures_out);
# logs: $S2S_FD_DATA/processed/logs. Steps that are already complete are skipped by the scripts.
set -e
REPO=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
MODE=${1:-all}
export S2S_FD_FIG_OUT=${S2S_FD_FIG_OUT:-$REPO/figures_out}
OUT=$(cd "$REPO/pipeline" && $PY -c "import fd_common as C; print(C.OUT_ROOT)")
LOG=$OUT/logs; mkdir -p "$LOG" "$S2S_FD_FIG_OUT"

run() {  # run <folder> <script> [log suffix]
  local T=1; case $2 in 07_SA_GW|08_Weights) T=${THREADS_BIG:-8} ;; esac
  echo "$(date '+%F %T') START $2$3" | tee -a "$LOG/progress.txt"
  (cd "$REPO/$1" && OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T $PY "$2.py") > "$LOG/$2$3.log" 2>&1 \
    || { echo "$(date '+%F %T') FAILED $2$3 (see $LOG/$2$3.log)" | tee -a "$LOG/progress.txt"; exit 1; }
  echo "$(date '+%F %T') DONE  $2$3" | tee -a "$LOG/progress.txt"
}

pipeline() {
  for s in 00_Cropland_Mask 01_ERA5L_Daily 02_S2S_Pentads 03_GW_Pentads 04_Standardize 05_Thresholds 06_FDII 07_SA_GW 08_Weights 09_Verification 10_Export_NetCDF; do run pipeline $s; done
  run figures Fig00_Prepare_Data            # derived fields used by all figures
  run figures FigS8_Component_Memory        # also caches the component autocorrelation used by step 11
  run pipeline 11_Damped_Persistence        # persistence-type benchmarks
  run pipeline 12_Logistic_Benchmark        # logistic-regression benchmark
  run pipeline 11_Damped_Persistence _lr    # verification against all benchmarks incl. logistic regression
}

sensitivity() {  # onset gate at the 80th / 95th percentile (Fig. S4): steps 06, 08, 09 on the same inputs
  for p in 80 95; do
    local D="${OUT}_on$p"; mkdir -p "$D"
    for f in 0_Inputs 1_Grid 1_ERA5L_Daily 2_S2S_Pentads 3_GW_Pentads 4_Standardized 5_Thresholds 7_SA_GW; do
      [ -e "$D/$f" ] || ln -s "$OUT/$f" "$D/$f"
    done
    for s in 06_FDII 08_Weights 09_Verification; do FD_OUT_ROOT="$D" FDII_ONSET_PCT=$p run pipeline $s _on$p; done
  done
}

figures() {
  for s in Fig01_Framework Fig02_FD_Climatology Fig03_Skill_vs_Persistence Fig04_Skill_Maps Fig05_Event_Verification Fig06_Case_Studies Fig07_Drivers Fig08_Cropland_Early_Warning FigS1_Precip_Skewness FigS2_Component_Redundancy FigS3_S2S_vs_Benchmarks FigS4_Onset_Sensitivity FigS5_Seasonal_Zonal_Skill FigS6_Operational_Skill_Maps FigS7_Onset_Sequence FigS8_Component_Memory FigS9_GW_Experiments; do run figures $s; done
}

case $MODE in
  all) pipeline; sensitivity; figures ;;
  pipeline) pipeline ;;
  sensitivity) sensitivity ;;
  figures) figures ;;
  *) echo "usage: $0 [all|pipeline|sensitivity|figures]"; exit 1 ;;
esac
echo "$(date '+%F %T') ALL DONE ($MODE)" | tee -a "$LOG/progress.txt"
