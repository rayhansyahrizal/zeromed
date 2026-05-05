# Project Layout

Navigation guide setelah cleanup (May 4, 2026).

## 📁 Root Level

```
zero-med/
├── PAPER_DRAFT.md                       ← Draft skripsi/paper
├── PIPELINE_COMPARISON.md               ← Comparison doc lama
├── pubmed_3_samples_qualitative_review.md
├── saran_dosen_rancangan_eksperimen.md  ← Reference saran dosen
├── PROJECT_LAYOUT.md                    ← (this file)
├── README.md
│
├── bimbingan/                           ← Slides + visualizations untuk bimbingan
│   ├── bimbingan_slides.html            ← Source HTML (edit-friendly)
│   ├── bimbingan_slides_standalone.html ← Self-contained (2.5 MB, 30 slides)
│   └── bimbingan_tables/                ← All PNG visualizations
│
├── analysis/                            ← Bootstrap results + per-sample caches
│   ├── tier1_*.json                     ← Tier 1 metrics + bootstrap CI
│   ├── iu_xray_*.json                   ← IU X-Ray bootstrap results
│   ├── subsample_curve.{json,py,png}
│   └── plot_subsample_curve.py
│
├── archive/                             ← Old/legacy results & scripts
│   ├── test_results*.json               ← Old test outputs
│   ├── prototypes.json, database.json   ← Old data files
│   ├── debug_metrics.py, image_captioning.py, etc.
│   ├── continual_1k.log, continual_1k_done.log
│   └── (old test_image_captioning_*.py variants)
│
├── Datasets/                            ← PubMed datasets
├── roco-dataset/                        ← ROCO radiology dataset
├── MedImageInsights/                    ← Main pipeline code (see below)
├── LAVIS/, RA-TTA/, RLCF/                ← External libraries (reference only)
├── Prototype-sampling/                  ← Older prototype work
└── venv/                                ← Python virtualenv
```

## 📦 MedImageInsights/ (Main Pipeline)

```
MedImageInsights/
├── (Core libs — imported by runners)
│   ├── medimageinsightmodel.py          ← MedImageInsight wrapper
│   ├── test_image_captioning_blip.py    ← Base class MedicalImageCaptioning
│   ├── tta_full_loss.py                 ← TTT module (original full loss)
│   └── tta_similarity_entropy.py        ← TTT module (similarity-entropy + continual support)
│
├── (Active databases — referenced by scripts)
│   ├── database_med.json                ← PubMed embedding DB (78 MB)
│   ├── database_roco.json               ← ROCO embedding DB (1.5 GB)
│   ├── database_iu_xray.json            ← IU X-Ray embedding DB (52 MB)
│   ├── iu_xray_split.json               ← IU X-Ray train/test split
│   └── tier1_per_sample_cache.json      ← Per-sample metrics cache (live)
│
├── (Active analysis output)
│   ├── tier1_bootstrap_table.json       ← Bootstrap CI table
│   └── iu_xdom_bootstrap.json           ← Cross-domain bootstrap
│
├── (Build/setup scripts)
│   ├── build_database.py                ← Build PubMed DB
│   ├── build_roco_database.py           ← Build ROCO DB
│   ├── build_iu_xray_database.py        ← Build IU X-Ray DB
│   └── split_iu_xray.py                 ← Generate IU X-Ray split
│
├── (ROCO experiment runners)
│   ├── run_roco_baseline_only_655.py
│   ├── run_roco_baseline_rag.py         ← (older variant, has fallback bug)
│   ├── run_roco_baseline_noprompt.py
│   ├── run_roco_smoke_test_fixed.py     ← RAG with fix (used for full 8173)
│   ├── run_roco_rag_ttt_655.py          ← RAG+TTT (used for full 8173)
│   ├── run_roco_rag_ttt_ablation.py     ← Ablation runner (N steps + LR)
│   ├── run_roco_continual_tta.py        ← NEW — continual TTA experiment
│   ├── run_roco_655_test.py             ← (older subset)
│   └── run_rag_ttt_similarity_entropy.py  ← (older PubMed runner)
│
├── (IU X-Ray experiment runners)
│   ├── run_iu_xray_baseline.py
│   ├── run_iu_xray_rag.py
│   ├── run_iu_xray_rag_ttt.py
│   ├── run_iu_xray_xdom_rag.py          ← Cross-domain (ROCO DB → IU test)
│   └── run_iu_xray_xdom_rag_ttt.py
│
├── (Metric / Bootstrap)
│   ├── compute_tier1_metrics.py         ← Compute 8 metrics from result JSONs
│   ├── compute_tier1_bootstrap.py       ← Bootstrap CI for paired comparisons
│   └── recompute_ablation_metrics.py    ← Add 8 metrics to ablation files
│
├── (Plotting / Analysis)
│   ├── render_bimbingan_tables.py       ← Tables 01-04 (main results)
│   ├── ablation_plot.py                 ← Tables 05-07 (ablation)
│   ├── analyze_when_ttt_wins.py         ← Tables 08-11 (when TTT wins)
│   ├── plot_result_comparison.py        ← Cross-condition comparison
│   ├── plot_roco_cumulative.py          ← Cumulative metrics ROCO
│   ├── plot_ttt_vs_rag_overlap.py       ← Overlap analysis
│   └── plot_continual_comparison.py     ← Continual TTA comparison
│
├── (Subdirs)
│   ├── results/                         ← All experiment outputs (json/official/)
│   ├── bimbingan_tables/                ← Generated PNG plots
│   ├── 2024.09.27/                      ← MedImageInsight model checkpoint
│   ├── MedImageInsight/                 ← Model code
│   ├── qualitative_analysis*/           ← Qualitative outputs
│   ├── docs/                            ← Documentation
│   ├── archive/                         ← Pre-existing legacy
│   ├── archive_legacy/                  ← Newly archived (smoke tests, debug)
│   ├── analysis_cache/                  ← Old snapshot caches
│   ├── logs/                            ← All .log files (25+ files)
│   ├── backups/                         ← .backup files
│   └── __pycache__/
│
└── pyproject.toml, uv.lock              ← Python deps
```

## 🚀 Quick Start

### Re-run main experiments
```bash
cd MedImageInsights/

# ROCO Baseline
uv run python3 run_roco_baseline_only_655.py --num_samples 8176

# ROCO RAG (with fix)
uv run python3 run_roco_smoke_test_fixed.py --num_samples 8176

# ROCO RAG+TTT
uv run python3 run_roco_rag_ttt_655.py --num_samples 8176

# IU X-Ray (in-domain)
uv run python3 run_iu_xray_baseline.py
uv run python3 run_iu_xray_rag.py
uv run python3 run_iu_xray_rag_ttt.py

# IU X-Ray (cross-domain, ROCO DB)
uv run python3 run_iu_xray_xdom_rag.py
uv run python3 run_iu_xray_xdom_rag_ttt.py
```

### Compute metrics + bootstrap CI
```bash
uv run python3 compute_tier1_bootstrap.py
```

### Generate visualizations
```bash
uv run python3 render_bimbingan_tables.py        # Tables 01-04
uv run python3 ablation_plot.py                   # Tables 05-07
uv run python3 analyze_when_ttt_wins.py           # Tables 08-11
uv run python3 plot_continual_comparison.py       # Continual TTA plot
```

## 📝 Key Files for Bimbingan

1. [bimbingan/bimbingan_slides_standalone.html](bimbingan/bimbingan_slides_standalone.html) — 30 slides ready
2. [bimbingan/bimbingan_tables/](bimbingan/bimbingan_tables/) — 18+ PNG visualizations
3. [PAPER_DRAFT.md](PAPER_DRAFT.md) — Paper draft with all results
4. [saran_dosen_rancangan_eksperimen.md](saran_dosen_rancangan_eksperimen.md) — Original advisor recommendations

## ⚠️ Files NOT Moved (paths hardcoded in scripts)

These remain at `MedImageInsights/` top level because scripts reference them with default args:

- `database_*.json` — retrieval databases (3 files)
- `iu_xray_split.json` — IU X-Ray train/test split (referenced by 7 scripts)
- `tier1_per_sample_cache.json` — live per-sample metrics (referenced by 6 scripts)
- `tier1_bootstrap_table.json` — live bootstrap output
- `iu_xdom_bootstrap.json` — cross-domain bootstrap output

## 🔒 Safe to Touch

- Anything in `archive/` and `MedImageInsights/archive_legacy/` — legacy, can delete to free space
- Anything in `MedImageInsights/analysis_cache/` — old snapshots, can delete
- `MedImageInsights/text_database_roco.json` (1.5 GB) is in `archive_legacy/` — orphan, only referenced by archived scripts

## 🚫 DO NOT Move

- `MedImageInsights/results/` — production outputs
- `MedImageInsights/2024.09.27/` — model checkpoint
- `MedImageInsights/MedImageInsight/` — model code
- Any `.py` at top level of `MedImageInsights/` — imports break if moved
- Database JSON at `MedImageInsights/` root — paths hardcoded in scripts
