================================================================================
PC2 SETUP INSTRUCTIONS -- A4 Phase 5 ML training
================================================================================
This folder is the hand-off package prepared on PC1 for PC2. It contains
the canonical v4 processed parquets (snapshots + trades_tagged, NO raw
MBO), the pilot verification script and its PC1 target, the A4 work-
split assignment, the pre-registration, the holdout specification, and
the pipeline scripts at HEAD.

Total folder size on PC1 at creation time: ~9.1 GB. No raw MBO event
parquets are included -- A4's ML training reads snapshots + trades only.

--------------------------------------------------------------------------------
1. COPY THIS ENTIRE FOLDER TO PC2'S LOCAL DRIVE
--------------------------------------------------------------------------------
Recommended: C:\MBO_2025_v4\  or  D:\MBO_2025_v4\

Do NOT run from the external / USB drive -- I/O will bottleneck A4.
The folder is ~9 GB so copying to local SSD is fast (< 2 minutes at USB
3.0 speeds).

--------------------------------------------------------------------------------
2. VERIFY THE TRANSFER
--------------------------------------------------------------------------------
From the root of the transfer folder on PC2:

    python verify_transfer.py

This reads manifest.csv and confirms every file is present with the
correct byte size. All checks must PASS before proceeding.

Optional (slower, ~30 min on SSD): full MD5 hash verification of a
random 10 percent sample:

    python verify_transfer.py --full

If any file is missing or mis-sized, re-copy from PC1 before moving on.

--------------------------------------------------------------------------------
3. VERIFY THE PYTHON ENVIRONMENT
--------------------------------------------------------------------------------
PC1's environment (frozen at package time):

    Python 3.12.10
    OS: Windows-11-10.0.26200-SP0

    databento     == 0.70.0
    joblib        == 1.5.3
    lightgbm      == 4.6.0
    matplotlib    == 3.10.8
    numpy         == 2.4.2
    pandas        == 3.0.1
    psutil        == 7.2.2
    pyarrow       == 23.0.1
    requests      == 2.32.5
    scikit-learn  == 1.8.0
    scipy         == 1.17.1
    torch         == 2.6.0+cu124
    xgboost       == 3.2.0

To match on PC2:

    python -m pip install --upgrade pip
    python -m pip install ^
      numpy==2.4.2 pandas==3.0.1 pyarrow==23.0.1 ^
      scikit-learn==1.8.0 scipy==1.17.1 ^
      lightgbm==4.6.0 xgboost==3.2.0 ^
      matplotlib==3.10.8 joblib==1.5.3 psutil==7.2.2 ^
      databento==0.70.0 requests==2.32.5

For PyTorch (GPU):
    python -m pip install torch==2.6.0+cu124 ^
      --index-url https://download.pytorch.org/whl/cu124

If PC2 has no NVIDIA GPU, install CPU-only torch instead:
    python -m pip install torch==2.6.0

CPU torch is acceptable for deep-learning archs (LSTM/CNN/Transformer)
but will be substantially slower. The A4 work-split estimates assume
roughly the same compute mix as PC1 -- if PC2 is materially slower
or faster, re-balance a4_work_split.csv before A4 starts.

--------------------------------------------------------------------------------
4. RUN THE PILOT VERIFICATION
--------------------------------------------------------------------------------
    cd pilot/
    python pilot_run.py

This produces pilot_results.json alongside pilot_results_pc1.json
(the PC1 target). Diff the two files:

    python -c "import json; a=json.load(open('pilot_results_pc1.json'));
               b=json.load(open('pilot_results.json'));
               print('train_auc  PC1=',a['results']['train_auc'],
                     ' PC2=',b['results']['train_auc']);
               print('val_auc    PC1=',a['results']['val_auc'],
                     ' PC2=',b['results']['val_auc']);
               print('test_auc   PC1=',a['results']['test_auc'],
                     ' PC2=',b['results']['test_auc'])"

Acceptance criteria:
  * Train AUC must match to 4 decimal places
  * Val AUC must match to 4 decimal places
  * Test AUC must match to 4 decimal places
  * Top 20 feature importances must be identical (same features in
    the same order, same integer importance values)
  * First 1000 test predictions must be byte-identical

PC1 pilot results (on 2026-04-17):
  train_auc = 0.681212
  val_auc   = 0.513205
  test_auc  = 0.513595
  top 5 features (by importance, descending):
    1. minutes_since_open (6491)
    2. total_ask_depth    (3462)
    3. total_bid_depth    (3274)
    4. depth_pctile_300s  (2873)
    5. depth_change_30s   (2389)
  train_fit_seconds = 13.42  (PC1 baseline: Intel i9, 32 GB RAM)
  total_elapsed = 61.34s

If ANY criterion above differs by more than 1e-4:
  STOP. Do NOT proceed to A4. Report the discrepancy to the user.
  Typical causes: library version mismatch, data corruption during
  transfer (re-run verify_transfer.py --full), different LightGBM
  BLAS backend, or floating-point compile options that differ
  between PC1 and PC2's Python distributions. Fix before A4.

The pilot val_auc / test_auc are barely above 0.5 -- that is EXPECTED
for the snapshot-only feature subset used here. The pilot's purpose is
DETERMINISM verification, not predictive quality. A4 will add features
from trades_tagged and MBO aggregates and produce meaningfully better
AUCs.

--------------------------------------------------------------------------------
5. REVIEW YOUR WORK ASSIGNMENT
--------------------------------------------------------------------------------
Open a4_work_split.csv. Filter to `assigned_pc == "PC2"`. Those are
the 23 (instrument, bucket) cells you will process. Do NOT process
PC1's cells -- PC1 is doing them in parallel.

Work-split summary (see a4_work_split_summary.txt for detail):
  PC1: 23 cells, 1104 runs, ~262 hours
  PC2: 23 cells, 1104 runs, ~262 hours
  Balance ratio PC1/PC2: 1.000

Per run (a single arch x horizon x feature_set on one cell), the
estimate model assumes:
  tree archs  = 0.5 min per 1M snapshot rows (calibrated from pilot)
  DL archs    = 5.0 min per 1M snapshot rows (rough)
  48 runs per cell = 6 archs x 4 horizons x 2 feature sets

--------------------------------------------------------------------------------
6. WAIT FOR THE A4 PROMPT
--------------------------------------------------------------------------------
Do not start A4 until the user provides the A4 execution prompt. The
pilot verification and work-split review must be confirmed first.

When ready, the A4 execution prompt will explain:
  - which script orchestrates A4 (likely scripts/phase5/phase5_ml.py
    plus a new per-cell wrapper for the v4 bucket structure)
  - which output files to produce and where to write them
  - how PC1 + PC2 reconcile / merge results at the end
  - the timing target (~11 days per PC wall time; may run in
    background indefinitely with periodic checkpoints)

--------------------------------------------------------------------------------
FOLDER CONTENTS
--------------------------------------------------------------------------------
processed/                    canonical v4 parquets for A4 ML training
  es/v4_morning_chunk/          36 files: snapshots + trades + ct_counts
  nq/v4_gapfill/                24 files: snapshots + trades
  cl/v4_gapfill/                36 files: snapshots + trades + ct_counts
  gc/v4_gapfill/                36 files: snapshots + trades + ct_counts
  zc/v4_gapfill/                24 files
  zs/v4_gapfill/                24 files
  he/                           24 files (v3 canonical; no reprocessing)
  le/                           24 files (v3 canonical; no reprocessing)

MASTER_FINDINGS/              authoritative reference docs
  preregistration_v4.txt
  v4/holdout_specifications.json
  v4/A3_bucket_stats_v2.csv        (46 (inst,bucket) cells)
  v4/G2_G3_summary.txt             (gap-fill reprocessing summary)
  v4/G3_*_verification.csv          (H1 and H4 fix verification)
  v4/deviations_log.txt
  v4/deviation_entry_5_draft.txt   (gap-fill authorization)
  v4/A3_pre_a4_diagnostics.txt
  v4/A3_pre_a4_H4_report.txt
  v4/disk_audit_summary.txt

scripts/                      pipeline code at HEAD
  pipeline/                     book_engine, flow_tagger, mbo_loader, etc.
  v4/                           bucket_assigner, a3_bucket_stats,
                                g1/g2/g3 verification + reprocessing

pilot/                        verification pilot
  pilot_run.py                  the deterministic pilot script
  pilot_results_pc1.json        PC1's target output (byte-level compare)
  pilot_run_pc1.log             PC1 stdout capture

a4_work_split.csv             46 rows, per-cell assignment to PC1/PC2
a4_work_split_summary.txt     human-readable work-split summary
manifest.csv                  every file in this folder: path, size, md5
verify_transfer.py            transfer-verification script
PC2_SETUP_README.txt          this file
