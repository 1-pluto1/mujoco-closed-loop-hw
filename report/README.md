# Technical Reports (`report/`)

This directory contains the formal bilingual technical reports (4–6 pages target in standard academic paper format) for **Closed-Loop Tabletop Manipulation in MuJoCo**.

## Files

- [`report_zh.md`](report_zh.md) — Formal Simplified Chinese technical report (中文正式报告)
- [`report_en.md`](report_en.md) — Formal English technical report (英文正式报告)

## Experiment Provenance & Artifacts

All methodology, system architecture, perception geometry, recovery state-machine logic, evaluation protocols, quantitative tables, and failure-case studies in Sections 1–6 reflect the verified 5-group × 15-episode NVIDIA A40 evaluation suite (`bd42397` / pinned LIBERO `8f1084e`, `deepseek-flash`):

1. **Ablation Comparison Table**: [`logs/ablation_libero_libero_object_t5_comparison.md`](../logs/ablation_libero_libero_object_t5_comparison.md) and each group's `logs/<exp_id>/summary.json`.
2. **Recovery & Failure Case Timelines**: `logs/<exp_id>/case_analysis.md`, raw `ep_XX_seedY.jsonl`, and corresponding dual-view PNGs under `logs/<exp_id>/keyframes/`.
3. **Demonstration Video Reference**: [`videos/demo.mp4`](../videos/demo.mp4) (`150.05s`, 1280×720 H.264 `yuv420p`, single-layer frame-accurate subtitles, verified within 120–180 seconds via `--strict-duration`).
4. **Paper / PPT / Pre Supporting Docs**: [`docs/README.md`](../docs/README.md) (complete architecture walkthrough, video storyboard & failure analyses, 15×5 result matrix, keyframe gallery, and presentation Q&A guide).

## PDF Export Reference

Either report can be exported to a 4–6 page PDF using Pandoc + XeLaTeX (or Typst / VS Code Markdown PDF):

```bash
# Example (English)
pandoc report/report_en.md -o report/report_en.pdf --pdf-engine=xelatex -V geometry:margin=2cm

# Example (Chinese, requires a CJK system font such as Noto Serif CJK SC)
pandoc report/report_zh.md -o report/report_zh.pdf --pdf-engine=xelatex -V CJKmainfont="Noto Serif CJK SC" -V geometry:margin=2cm
```
