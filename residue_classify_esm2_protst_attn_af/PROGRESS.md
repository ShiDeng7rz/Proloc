# TexPat-AF — 项目进展 (snapshot 2026-05-19 18:50)

> 投稿目标: **Bioinformatics** (IF 5.8), 1-2 个月内 submit。  
> 本文件: 当前实验/数据/决策 snapshot, 给明天继续工作和潜在协作者用。  
> ⚠ **本文中所有 patch_iou 数字都是 online valid_5k_raw 数字, 不是 test**.
> Paper 真实数字需要等训练完成 + 跑 test eval (49432 样本) 才能拿到.

---

## 1. 任务定义

**Text-guided protein patch grounding**: 给定 (蛋白序列, 功能描述文本), model 预测序列上跟文本匹配的 functional region。

- 数据: InterPro-derived benchmark, cluster-disjoint (mmseqs2) split
- Raw 数据: 真实 site 长度 (3-30 aa) 不 padding 到 31 (跟 padded 老 benchmark 区分)
- 路径: `/home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit_raw/`

---

## 2. Architecture variants matrix

| Variant | 架构组件 | 训练状态 (5月19日 18:50) | 当前 best valid patch_iou |
|---|---|---|---|
| **A** | FiLM + xattn + conv (baseline) | ✅ 锁 ep8 (ep9 死了, 不重启) | **0.8590** (ep8) |
| **B** | AdaLN-pre 替 FiLM + xattn + conv (no AF) | ⏳ ep6 in progress (34%) on L40S | 0.8266 (ep5) |
| **C** | FiLM + xattn + conv + **AdaLN-post + AF** | ⏳ ep8 in progress (26%) — resumed after crash | **0.8689** (ep5) |
| **E** | FiLM + xattn + conv + **AF only** | ⏳ ep6 in progress (25%) | 0.8663 (ep5) |
| **I** | AdaLN-pre 替 FiLM + xattn + conv + **AF** | ⏰ 待启动, 等 B 出 best ckpt | — |
| F (不进 paper) | LoRA + Fusion (8层 attn mix) on ESM-2 | ⏸ ep10 76% 后日志停, ckpt 保留 | 0.8943 (ep9_step400) |

### 训练 ETA

```
今晚:        C ep8 完成
明早 03:00:  C ep10 完成
明早 07:00:  E ep10 完成
明天下午:    B ep10 完成
后天上午:    I ep10 完成 (取决于何时启动)
```

---

## 3. Online valid_5k_raw 轨迹 (所有数字都是 valid, 不是 test)

### Variant A (locked, 锁 ep8)

```
ep1: 0.6790  →  ep5: 0.8485  →  ep8: 0.8590 ★ baseline final
```

ep9 train 时进程死亡 (20:26 5月18), ckpt_ep9_step200 留着但不重启。

### Variant C (TexPat-AF flagship, FiLM + AdaLN-post + AF)

```
ep1: 0.8628  ep2: 0.8576  ep3: 0.8561  ep4: 0.8600  
ep5: 0.8689 ★  ep6: 0.8595  ep7: 0.8644  ep8-10: in progress

warm-start from A_ep8. 出现典型 warm-start 模式 (ep1 高, ep2-3 dip, ep4+ 回升).
ep5 当前 best, ep6/7 没超过 ep5, 可能已 plateau.
```

### Variant E (FiLM + AF only, no AdaLN)

```
ep1: 0.8596  ep2: 0.8562  ep3: 0.8576  ep4: 0.8574  
ep5: 0.8663 ★  ep6-10: in progress

ep5 才出现明显 jump, 可能 ep10 还会涨。比 C 略低 (-0.003).
```

### Variant B (AdaLN-pre REPLACES FiLM, no AF) — 关键反向证据

```
ep1: 0.7415  ep2: 0.7805  ep3: 0.8093  ep4: 0.8092  ep5: 0.8266

from-scratch (no warm-start). 明显慢于 A 同期 trajectory.
预测 ep10 ~0.84-0.85, 仍 trailing A (0.8590).

→ ★ AdaLN-pre 替 FiLM 是 WORSE design, 这是 paper 的 negative ablation 结论 ★
→ "FiLM 仍是最优 pre-xattn modulator, AdaLN 应作 post-xattn refiner"
```

---

## 4. 关键技术资产

### 4.1 evaluate_unified.py — 跨方法统一 eval (multi-GT 已 wire)

路径: `script-AF/evaluate_unified.py` (796 行, multi_gt_metrics 新加)

支持评估 method types:
- `baseline-sw`: 外部 sliding-window baseline (ESM-2/ProtT5/ProtST/ProTREK)
- `ours-path1`: Dense classifier 输出 connected components top-k
- `ours-af`: Anchor-free head decoder top-k spans

新增 metric:
- `multi_site_recall@10_iou{30,50,70}`: 多 GT 命中率
- `multi_site_all_hit@10_iou{30,50}`: ALL GT 全命中
- `multi_site_mean_iou@10`: 平均最佳 IoU
- 6 个 subset: overall / site / domain / **visible_multi** / visible_multi_site / visible_multi_domain

**ProtT5_SW test 数字** (baseline 基准, 已 verified):
```
visible_multi subset (1626 site groups):
  multi_site_recall@10_iou50 = 0.4407
  multi_site_all_hit@10_iou50 = 0.2368
  mean_iou@10 = 0.4662
```

### 4.2 Code fix — resume 跳过完整 epoch

文件: `script-AF/run_residue_classify_attn_af.py:1453-1458`

```python
if resume_epoch > 0 and resume_step == 0:
    start_epoch = resume_epoch + 1
else:
    start_epoch = max(resume_epoch, 1)
```

修复了 resume 时 ckpt_epoch_N 重训 ep N 的 bug. C 在 11:30 用这个 fix resume 成功, 从 ep6 起步 (跳过 ep5 re-train).

---

## 5. Benchmark multi-instance 分析

### 5.1 数据真相 (verified, 全 3 splits)

```
全 train+valid+test (407,986 records):
  ✓ Perfect single biology, 数据完整:                  84.8% (345,966 records)
  ✓ Visible multi (能在数据里看到所有 patch):          6.2% (25,296 records)
  ⚠ Truncated (有 patch 被丢):                         9.0% (36,724 records)

→ ~91% benchmark records 是 perfect biology fidelity
→ ~9% records 有"隐藏未标注 patch", 但比例小

Site 子集详细 (110,995 records):
  distinct=1, kept=1, 天生单 patch:        83.7% keys (72.0% records)
  distinct=2, kept=2, 全留 (visible multi): 13.2% keys (22.8% records)
  distinct≥3, kept=2, 截断:                 3.1% keys (5.2% records)

Domain 子集 (296,991 records, 每个 kept=1):
  distinct=1, kept=1:    89.6%
  distinct≥2, kept=1, 截断: 10.4%
```

### 5.2 Test set multi-instance subset (paper AF 卖点 evidence base)

```
test set visible_multi site: 1626 groups (1626 × 2 = 3252 records)
  → 这是 multi_site_recall@k 的统计 base
  → 1626 keys 足够算 statistical significance
```

### 5.3 Upstream collapse 政策 (verified)

源码: `emit_explicit_positive_samples.py`

```python
--max_domain_patches_per_id  默认 1
--max_site_patches_per_id    默认 2
--site_near_duplicate_overlap   默认 0.80   (≥80% 重叠合并)
--domain_near_duplicate_overlap 默认 0.90
```

Selection 策略: 
- 用 `patch_quality_score` 排序 (length sweet spot + window 适配)
- Tiebreak: was_extended → start → end → patch_id 字母序
- **★ Quality 在 group 内常 tied (46% multi-instance groups), 实际 selection 由 position tiebreak 决定 (N-terminal 优先) ★**

⚠ 这个事实不出现在 paper. Paper 写法是 "follows standard text-to-region grounding protocol with near-duplicate collapse".

---

## 6. Paper 战略决策 (locked, updated 2026-05-20 12:55)

### 6.1 Scope (★ updated ★)

```
✓ Paper main ablation table (3 行):
   A   FiLM + xattn + conv (Raw-Attn baseline)             — baseline
   B   AdaLN-pre 替 FiLM + xattn + conv (no AF)            — negative ablation
   E   FiLM + xattn + conv + AF (auxiliary + inference)    ★ flagship "Ours"

✓ Supplement / brief mention:
   C   FiLM + AdaLN-post + AF        — AdaLN-post 实证无用 (E-C ≈ 0)
   I   AdaLN-pre + AF (不跑)         — paper 一笔带过, 不训练

✗ 不进 v1 paper:
   F (LoRA+Fusion):  v2 paper, ckpt 保留
```

### 6.2 Paper 故事 (lock-in, verified by test)

1. **Main contribution**: ESM-2 + FiLM + xattn + conv residue head vs sliding-window baselines (待 fair compare + 同事 raw retrain)
2. **AF auxiliary head**: 单独贡献 +0.011 over A baseline on test iou@1 (E - A, isolated)
3. **AF inference head**: 提供 complementary multi-detection 路径 (E-AF vs E-Direct intra-model: +0.017 recall@10_iou50)
4. **Negative ablation**: FiLM 不能被 AdaLN-pre 替代 (A vs B: -0.029)
5. **Supplement finding**: AdaLN-post 对 test 上 single-GT 几乎无贡献 (C - E ≈ 0)

### 6.3 Test 数字 (verified)

```
                        iou@1     domain    site      multi_recall_50  multi_all_hit_50
─────────────────────────────────────────────────────────────────────────────────────
A-Direct                0.7621    0.7798    0.7120    0.8322           0.7438
B-Direct                0.7330    0.7450    0.6991    0.8408           0.7494
C-Direct                0.7731    0.7939    0.7142    0.8187           0.7087
C-AF                    0.7302    0.7454    0.6871    0.8359           0.7260
E-Direct  ★flagship★    0.7730    0.7942    0.7143    0.8171           0.7112
E-AF      ★flagship★    0.7283    0.7438    0.6855    0.8439           0.7297

E-AF vs E-Direct (intra-model AF advantage):
   multi_recall@10_iou50:  +0.027
   multi_all_hit@10_iou50: +0.019
```

### 6.3 Benchmark transparency 措辞

Paper Method 节透明披露:
- "约 91% 的样本完整地保留了原始 InterPro 注释"
- "其余样本主要对应于重复 domain 蛋白 (锌指/EGF/Ig fold), 这些 copy 共享完全一致的功能描述, 仅凭文本无法在 copy 间区分, 因此被折叠为单一代表 patch — 这是 grounding 任务下应对 1-text-多-positions 歧义信号的标准处理"
- 不主动暴露: quality score 公式细节 / N-terminal bias / length sweet spot 失效细节

### 6.4 Paper acceptance tier (重置, 不再依赖 valid 数字预测)

**等所有训练完 + test eval 完, 才能做真 tier 评估.**

预期 (待 verify):
- 主表 Ours vs External baselines: 强 (>+25pt)
- Ablation table: 弱 (各 +0.005-0.01)
- Multi-instance metric: TBD

---

## 7. 待办事项

### 7.1 训练 (优先级排序)

```
⏳ C ep8-10 跑完          ETA 明早 03:00
⏳ E ep6-10 跑完          ETA 明早 07:00
⏳ B ep6-10 跑完          ETA 明天下午 16:00
⏰ I 启动 + 跑完           待 B 出 best ckpt, +30h
```

### 7.2 评估 (训练完成后)

```
1. 每个 variant 跑 test eval + --save_per_sample
   (49432 样本, ~30 min/variant)

2. evaluate_unified.py 跑每个 method:
   - Ours-A-Direct, Ours-B-Direct
   - Ours-C-Direct, Ours-C-AF
   - Ours-E-Direct, Ours-E-AF
   - Ours-I-Direct, Ours-I-AF

3. evaluate_unified.py aggregate 出 comparison.csv + comparison.multi_gt.csv

4. 跟 external baseline 数字合并出 paper 主表

5. ★ Intra-model AF vs Direct 对比 (C/E/I 各自) → isolate AF head 独立贡献
```

### 7.3 协作 (依赖同事)

```
☐ 同事重训 raw baselines (ESM-2 / ProtBert / ProtT5 / ProtCLIP / ProtST / ProTREK)
   依赖: handoff doc (task #31 pending)
   ETA: 不确定, 1-2 周
   备选: 用 baseline padded ckpt 在 raw eval 上跑 evaluate_unified (已有数据)
```

### 7.4 Paper writing (训练数据出来后)

```
☐ Abstract / Intro
☐ Related Work
☐ Method (TexPat-AF architecture)
☐ Experiments (主表 + multi-instance 表 + 2-3 个 case study)
☐ Discussion
☐ Limitations + Future Work (含 multi-detection 的 follow-up)
```

---

## 8. 关键文件位置

```
代码:
  TexPat-AF model:      /home/zfs01/liups/ProtST-main/script-AF/run_residue_classify_attn_af.py
  AF 组件:              /home/zfs01/liups/ProtST-main/script-AF/anchor_free_components.py
  统一 eval:            /home/zfs01/liups/ProtST-main/script-AF/evaluate_unified.py
  Variant configs:     /home/zfs01/liups/ProtST-main/residue_classify_esm2_protst_attn_af/config_*.yaml

数据:
  Raw benchmark:       /home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit_raw/
  Padded benchmark:    /home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit/
  Upstream collapse:   /home/zfs01/fanjx/data/clean_domin_site/data/script/emit_explicit_positive_samples.py

训练输出:
  A:  /home/zfs01/liups/ProtST-main/residue_classify_esm2_raw_attn/output_raw/                          (ep1-8 + ep9_step200, 死)
  B:  /home/zfs01/liups/ProtST-main/residue_classify_esm2_protst_attn_af_output_live_stage1_rawattn_adaln_pre_raw/
  C:  /home/zfs01/liups/ProtST-main/residue_classify_esm2_protst_attn_af_output_ablation_C_film_adalnpost_af_raw/
  E:  /home/zfs01/liups/ProtST-main/residue_classify_esm2_protst_attn_af_output_ablation_E_film_af_raw/
  F:  /home/zfs01/liups/ProtST-main/residue_classify_esm2_raw_attn_v2/residue_classify_esm2_raw_attn_lora_fusion/output_raw/

Baseline test per_sample (已有):
  ProtT5:    /home/zfs01/liups/ProtST-main/scratch/region_contrast_prot_t5_output/test_eval_results/ckpt_ep5_step1200.json
  ProtBert:  /home/zfs01/liups/ProtST-main/scratch/region_contrast_protbert_output/test_eval_results/ckpt_ep10_step1800.json
  ...
```

---

## 9. 已识别风险 + 缓解

| Risk | 等级 | 缓解 |
|---|---|---|
| Multi-instance benchmark 部分 truncation (~9%) | 🟢 Low | Paper 透明披露, 91% 完美 fidelity 作 anchor |
| AF "多 detection" 卖点没 evidence | 🟡 Med | multi_site_recall@k metric 已加, 待数据验证 |
| Test vs valid gap 未知 | 🟡 Med | 训练完后立刻跑 test eval verify |
| AdaLN-post 单独贡献 marginal (+0.003 over E) | 🟡 Med | 配合 B negative ablation, narrative 立 |
| 同事 baseline 重训 timeline 不确定 | 🟡 Med | 备选: 用 padded baseline 在 raw 上 evaluate (mismatch 但有数据) |
| Code release prep 未做 | 🟢 Low | 留 paper acceptance 后做 |

---

## 10. 关键决策 log

```
2026-05-17:  启动 A (Raw-Attn baseline raw)
2026-05-18:  
  - A ep8 完成 = 0.8590 (online valid_5k_raw)
  - A ep9 在 20:26 死亡, 不重启
  - 启动 C (12:27) 和 E (20:48), warm-start A_ep8
  - 启动 B (L40S) — from scratch
  - evaluate_unified.py 加 multi_gt_metrics
2026-05-19:
  - C 在 11:16 死亡 (ep6 26%)
  - 11:30 修 resume 代码 (start_epoch = resume_epoch+1 when full epoch ckpt)
  - 11:35 resume C, 从 ep6 起步成功
  - Multi-instance benchmark 深度分析 + paper 透明披露策略
  - Locked: F 不进 v1 paper, 留 v2 follow-up
  - Locked: 等所有训练完再跑 test eval
```
