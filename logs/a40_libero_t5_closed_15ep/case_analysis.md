# Case Analysis: `a40_libero_t5_closed_15ep`

## 1. 抓空后自动重抓成功候选（用于 2~3 分钟录屏）

- **Ep 01 (seed=0)**: score=100, steps=4, rec=1/1, log=`logs/a40_libero_t5_closed_15ep/ep_01_seed0.jsonl`
- **Ep 02 (seed=1)**: score=100, steps=4, rec=1/1, log=`logs/a40_libero_t5_closed_15ep/ep_02_seed1.jsonl`
- **Ep 03 (seed=2)**: score=100, steps=4, rec=1/1, log=`logs/a40_libero_t5_closed_15ep/ep_03_seed2.jsonl`
- **Ep 05 (seed=4)**: score=100, steps=4, rec=1/1, log=`logs/a40_libero_t5_closed_15ep/ep_05_seed4.jsonl`
- **Ep 06 (seed=5)**: score=100, steps=4, rec=1/1, log=`logs/a40_libero_t5_closed_15ep/ep_06_seed5.jsonl`

## 2. 典型失败案例（报告至少分析 2 个）

- **Ep 04 (seed=3)**: score=50, steps=12, reason=`MISSED_GRASP`, log=`logs/a40_libero_t5_closed_15ep/ep_04_seed3.jsonl`
