# Technical Reports (`report/`)

This directory contains the formal bilingual technical reports (4–6 pages target in standard academic paper format) for **Closed-Loop Tabletop Manipulation in MuJoCo**.

## Files

- [`report_zh.md`](report_zh.md) — Formal Simplified Chinese technical report (中文正式报告)
- [`report_en.md`](report_en.md) — Formal English technical report (英文正式报告)

## Synchronizing Experimental Data After A40 Runs

All methodology, system architecture, perception geometry, recovery state-machine logic, and evaluation protocol sections match the current implementation (`env/`, `control/`, `eval/`). Quantitative result cells and failure-case entries in Sections 4–5 are marked as pending until the post-upgrade A40 evaluation suite finishes.

After running `bash scripts/run_all.sh`, fill Sections 4–5 directly from the generated artifacts:
1. **Ablation Comparison Table**: `logs/ablation_libero_libero_object_t5_comparison.md` and each group's `logs/<exp_id>/summary.json`.
2. **Recovery & Failure Case Timelines**: `logs/<exp_id>/case_analysis.md`, raw `ep_XX_seedY.jsonl`, and corresponding dual-view PNGs under `logs/<exp_id>/keyframes/`.
3. **Demonstration Video Reference**: `videos/demo_final_2_3min.mp4` (verified within 120–180 seconds via `--strict-duration`).

## PDF Export Reference

Either report can be exported to a 4–6 page PDF using Pandoc + XeLaTeX (or Typst / VS Code Markdown PDF) once Sections 4–5 are populated with final figures and tables:

```bash
# Example (English)
pandoc report/report_en.md -o report/report_en.pdf --pdf-engine=xelatex -V geometry:margin=2cm

# Example (Chinese, requires a CJK system font such as Noto Serif CJK SC)
pandoc report/report_zh.md -o report/report_zh.pdf --pdf-engine=xelatex -V CJKmainfont="Noto Serif CJK SC" -V geometry:margin=2cm
```
