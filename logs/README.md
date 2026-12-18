# Experiment Logs & Evaluation Artifacts (`logs/`)

This directory stores reproducible evaluation artifacts produced by `eval/run_15_episodes.py`, `eval/run_ablation.py`, and `eval/extract_failure_cases.py`.

## Directory Layout

Each experiment group writes to `logs/<experiment_id>/`:

```text
logs/
├── ablation_<backend>_<suite>_t<id>_comparison.md   # Cross-group ablation comparison table
└── <experiment_id>/
    ├── summary.json                                 # Run metadata, git revisions, aggregate & per-episode metrics
    ├── summary.md                                   # Human-readable aggregate and per-episode Markdown tables
    ├── case_analysis.md                             # Recovery demo candidates & failure case VLM timelines
    ├── ep_01_seed0.jsonl ... ep_15_seed14.jsonl     # Step-by-step raw VLM plans, verdicts & recovery logs
    └── keyframes/                                   # Selected gridded dual-view PNG keyframes
```

## Version Control Policy

- **Tracked in Git**: `*.jsonl`, `*.json`, `*.md`, `*.csv`, curated keyframe screenshots (`*.png`), and the final compiled demonstration video (`videos/demo.mp4`).
- **Excluded via `.gitignore`**: Raw per-episode MP4 recordings (`videos/*` except `videos/demo.mp4`), model weights (`*.pt`, `*.pth`, `*.safetensors`, `*.ckpt`), and local credentials (`.env`, `env.sh`).
