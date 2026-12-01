#!/usr/bin/env bash
# Full experiment run, ordered so that a complete (if coarser) set of results
# exists as early as possible. Every stage is restartable: rerun this script
# and finished folds / curve points are skipped (caches in results/cache/).
#
#   1. LOMO, 3 models, primary labels                      (~20 min on 4 CPU cores)
#   2. learning curves with 3 repeats (PLAN fallback level) (~65 min)
#   3. LOMO on the rawclock label variant                   (~20 min)
#   4. LOMO with uncapped TabPFN                            (~50 min)
#   5. learning curves extended to 10 repeats               (~150 min)
#
# Usage: scripts/run_full.sh            (from the repo root)
set -euo pipefail
PY="${PY:-.venv/bin/python}"
RUN="$PY -m tracking_events.run_experiments"
mkdir -p logs
stamp() { echo "[run_full] $(date -u +%H:%M:%S) $*"; }

stamp "stage 1: lomo";                  $RUN --stage lomo;                        touch logs/.done_lomo
stamp "stage 2a: curve_rows x3";        $RUN --stage curve_rows --repeats 3
stamp "stage 2b: curve_matches x3";     $RUN --stage curve_matches --repeats 3;   touch logs/.done_curves3
stamp "stage 3: rawclock";              $RUN --stage rawclock;                    touch logs/.done_rawclock
stamp "stage 4: tabpfn_full";           $RUN --stage tabpfn_full;                 touch logs/.done_tabpfn_full
stamp "stage 5a: curve_rows x10";       $RUN --stage curve_rows --repeats 10
stamp "stage 5b: curve_matches x10";    $RUN --stage curve_matches --repeats 10;  touch logs/.done_curves10
stamp "final report";                   $RUN --stage report --repeats 10;         touch logs/.done_all
stamp "all stages finished"
