# 项目文档总索引与自助阅读指南（`docs/`）

本目录沉淀了本项目的**完整原理详解、代码模块地图、演示视频逐帧失败剖析、论文/PPT 直接可用数据与配图库、以及答辩 Pre 讲稿与高频 Q&A**。阅读本目录与 [`report/`](../report/README.md)，即可在不额外沟通的前提下独立完成**论文撰稿、PPT 制作、口头汇报（Pre）准备及代码原理核查**。

---

## 按需求快速跳转

| 你当前要做什么 | 推荐阅读顺序（按优先级） |
|---|---|
| **写正式论文 / 技术报告** | 1. 中英文定稿报告：[`report/report_zh.md`](../report/report_zh.md) / [`report/report_en.md`](../report/report_en.md)<br/>2. 可直接复制的数据表、带图注关键帧图库与**严谨措辞避坑清单**：[`paper_and_ppt_assets.md`](paper_and_ppt_assets.md)<br/>3. 5 组对比原始总表：[`logs/ablation_libero_libero_object_t5_comparison.md`](../logs/ablation_libero_libero_object_t5_comparison.md) |
| **做答辩 PPT** | 1. 演示视频分镜剖析与 **10 页 PPT 模板**：[`demo_storyboard_and_pre_guide.md`](demo_storyboard_and_pre_guide.md)<br/>2. 直接可用的指标表、15×5 逐局矩阵与精选高清截图索引：[`paper_and_ppt_assets.md`](paper_and_ppt_assets.md)<br/>3. 最终演示视频成品（`02:30`）：[`videos/demo.mp4`](../videos/demo.mp4) |
| **准备口头汇报（Pre）与答辩 Q&A** | 1. Pre 三段式讲稿框架 + **8 个高频答辩问题标准话术**：[`demo_storyboard_and_pre_guide.md`](demo_storyboard_and_pre_guide.md)<br/>2. 原理白话详解（开/闭环、2D→3D、动作原语、Recovery、与 Fast-RUA / PEAR 对比）：[`system_walkthrough.md`](system_walkthrough.md) |
| **搞懂代码是怎么实现的** | 1. 端到端执行时序图、模块代码地图、关键超参数与日志字段词典：[`system_walkthrough.md`](system_walkthrough.md)<br/>2. 环境安装与复现命令：[`README_zh.md`](../README_zh.md) / [`README.md`](../README.md) |

---

## 文档清单

1. **[`system_walkthrough.md`](system_walkthrough.md)** — **系统原理、代码全解与常见疑问白话说明书**
   - 端到端完整执行时序图（从环境洗牌到闭环恢复结束）
   - 全仓模块级代码地图（每个 `.py` 文件的职责、核心函数与关键默认参数）
   - 7 个最容易混淆的核心概念白话拆解（开环 vs 闭环、动作原语与 robosuite/MuJoCo 关系、纯 RGB-D 2D→3D 反投影、扰动机制为何不是瞬移、事件驱动静态验收为何不是流式喂视频、显式恢复状态机 5 大机制、与 Fast-RUA / PEAR 对比）
   - 全部核心指标计算公式与 `summary.json` / `ep_XX_seedY.jsonl` 字段说明

2. **[`demo_storyboard_and_pre_guide.md`](demo_storyboard_and_pre_guide.md)** — **演示视频分镜剖析、失败案例与 PPT / Pre 指南**
   - 最终演示视频 [`videos/demo.mp4`](../videos/demo.mp4)（`150.05 s`）精确时间轴
   - 5 个章节中每一次失败与自主恢复的完整拆解（含坐标、夹爪宽度、VLM 判定与对应关键帧）
   - 全量 60 局闭环测试中的全部 4 例真实失败归因与改进方案
   - 推荐 10 页答辩 PPT 结构、Pre 口头讲稿框架与 8 个老师高频追问标准回答

3. **[`paper_and_ppt_assets.md`](paper_and_ppt_assets.md)** — **论文 & PPT 直接可用数据表、图库与写作避坑清单**
   - 5 组定量总表、延迟/Token/缓存拆解表、VLM 异常类型触发频次分布表、15×5 逐局明细矩阵
   - 按叙事主题整理好的关键帧配图库（172 张 `G1/G2/G4/G5` 双视角 + 53 张 `G3` 单全局视角，附精确相对路径 + 可直接使用的中英文图注）
   - 6 条**严谨学术措辞避坑清单**（明确标注“❌ 不要怎么写 / ✅ 应该怎么写”，防止论文或 PPT 出现越界表述）

---

## 核心交付物位置速览

- **最终演示视频（已上传至本仓库）**：[`videos/demo.mp4`](../videos/demo.mp4)（`02:30` / `150.05 s`，`1280×720 H.264`，`35.3 MB`）
- **中英文正式课程报告**：[`report/report_zh.md`](../report/report_zh.md)、[`report/report_en.md`](../report/report_en.md)
- **5 组 75 局完整原始日志与关键帧**：[`logs/`](../logs/README.md)（含统一对比表 [`logs/ablation_libero_libero_object_t5_comparison.md`](../logs/ablation_libero_libero_object_t5_comparison.md)）
