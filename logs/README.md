# 运行日志目录（`logs/`）

本目录用于存放 15 局随机评测与对照实验的原始运行日志（`.jsonl`）、汇总统计（`summary.json` / `summary.md`）以及报告所需的少量关键帧截图（`.png`）。

> **Git 提交规范**：
> - 允许提交：`*.jsonl`、`*.json`、`*.md`、`*.csv`、以及精选关键帧截图（`.png`）。
> - 禁止提交：大体积录屏文件（`*.mp4`）、模型权重（`*.pt` / `*.safetensors`）和 `.env` 密钥（已在 `.gitignore` 中屏蔽）。
