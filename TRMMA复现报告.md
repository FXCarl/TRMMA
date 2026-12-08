# TRMMA 本地复现与复实验报告

> 复现对象：`https://github.com/FXCarl/TRMMA`（上游论文 ICDE 2025，Wei Tian / Jieming Shi / Man Lung Yiu，
> *Efficient Methods for Accurate Sparse Trajectory Recovery and Map Matching*）
> 复现机器：ROG15-ZC（Windows 11 Pro / Ryzen 9 5900HS / 40 GB RAM / RTX 3070 Laptop 8 GB）
> 复现日期：2026-12-08　代码基线 commit：`17922e9 official code`

---

## 0. 结论速览

- **流程复现通过**：`数据 → prepare_workspace → train_mma → infer_mma → train_trmma → infer_trmma` 六个阶段在本机全部跑通，单条命令可端到端重跑，日志与指标全部落盘。
- **方法有效性复现通过**：在自建基准上，TRMMA 的 F1 = **58.0%**、Accuracy = **41.1%**，显著高于线性插值基线（F1 32.4% / Acc 23.6%，**+25.6 / +17.5 个百分点**）；MMA 的 Map Matching F1 = **90.6%**，把 MMA 的段序列作为 TRMMA 输入的链路（gps2seg）工作正常（F1 57.99 vs 最近路段策略 57.56）。
- **绝对数值未复现**（论文 PT γ=0.1：TRMMA F1 75.87% / Acc 57.83% / MAE 84.1 m）。原因不是代码，而是**数据**：官方预处理数据托管在 OneDrive，本机网络不可达，因此改用自建 Porto 风格合成基准（7 600 条轨迹 / 6 273 段 160 m 均匀网格），规模与路网复杂度都远低于论文的 101 万条 / 11 491 段。
- **复实验结论**：DA 路由 > 最短路径 > 最快路径（F1 58.0 / 50.6 / 48.1）；把保留比例从 0.1 提到 0.3，TRMMA 的 F1 从 58.0% 升到 **79.7%**、Accuracy 从 41.1% 升到 **70.4%**（同时线性基线 53.2% / 46.2%），与论文"稀疏度越低恢复越准"的趋势一致。同时得到一个重要负面结论：在 160 m 均匀网格上"最近路段"几乎无歧义，导致 TRMMA-Near ≈ TRMMA，**该合成数据无法复现论文中 MMA 相对 Nearest 的增益**。

---

## 1. 环境与依赖

上游 README 要求 Python 3.8 + PyTorch 1.13 + CUDA 11 + Ubuntu 20.04。本机是 Windows 11 + Python 3.12，必须做版本适配。

| 组件 | 上游要求 | 本机实际 |
|---|---|---|
| OS | Ubuntu 20.04 | Windows 11 Pro 26100 |
| Python | 3.8 | 3.12.3（`.venv`） |
| PyTorch | 1.13 + CUDA 11 | **2.5.1+cu121**（RTX 3070 Laptop，driver 616.92） |
| numpy / pandas | 未限定 | 1.26.4 / 2.2.3 |
| geopandas / shapely / pyproj | 未限定 | 1.0.1 / 2.0.6 / 3.8.0 |
| networkx / rtree / numba | 未限定 | 3.7 / 1.3.0 / 0.61.0 |
| microdict | 必需 | **无 cp312 wheel → 用纯 Python 字典兜底**（见 §2） |
| tensorboard / tqdm / haversine | 未限定 | 2.22.0 / 4.70.1 / 2.9.0 |

搭建记录：`_setup_torch3.log`（torch 离线 wheel `_wheels/torch-2.5.1+cu121-cp312-cp312-win_amd64.whl`）、`_setup_deps.log`（其余依赖）。

---

## 2. 为了让上游代码在本机跑通，做的 6 处适配

修改全部集中在"移植性"上，**没有改动任何模型结构、损失函数或评测口径**（`git diff --stat`：7 个源文件 changed, +36 / −9，另有新增 `repro/` 脚本目录）。

| 文件 | 改动 | 原因 |
|---|---|---|
| `preprocess/dam.py` | `microdict.mdict` 导入失败时回退到 `dict` 工厂 | microdict 只有 cp39 及更早的 wheel，Python 3.12 无法安装；本数据规模下纯字典足够 |
| `preprocess/seg_info.py` | 补 `import networkx as nx` | 原文件使用 `nx` 但未导入，Python 3.8 下靠间接导入侥幸可用，3.12 直接 NameError |
| `utils/map.py`（2 处类） | 解析 `edgeOSM.txt` / `wayTypeOSM.txt` 时跳过字段不足的行 | Windows 文本模式写 CSV 会把 `\r\n` 变成 `\r\r\n`，产生空行，原代码 `int(item_list[1])` 越界 |
| `train_mma.py` / `train_trmma.py` | `num_workers=8` → `opts.num_worker`（3 处 DataLoader） | Windows 下多进程 DataLoader（spawn）会重复导入主模块并重复建图，直接卡死；统一改为可配置（本次用 0） |
| `train_mma.py` / `train_trmma.py` | `(i+1) % (len(iterator)//10)` 增加 `len(iterator) >= 10` 保护 | 测试集 batch 数 < 10 时 `//10 == 0` 触发 ZeroDivisionError；本数据 800 条测试轨迹正好踩中 |
| 新增 `repro/` 目录 | 数据生成、流水线驱动、线性基线、最近路段序列、汇总脚本 | 上游只给算法不给可复现实验脚本；这些脚本不参与模型计算，只负责"把实验跑起来 + 出数" |

---

## 3. 数据：官方数据不可达，改用合成 Porto 风格基准

上游 README 的数据在 `https://1drv.ms/f/c/a9118c0e680825ca/...`，本机网络无法下载（这也是唯一实质性的复现偏离）。

`repro/gen_porto_synthetic.py` 生成的替代基准严格遵循上游的数据契约（`oid,tid,offsets,path,raw,low` 六列 CSV + `map/nodes.shp`、`map/edges.shp`）：

- **路网**：在官方 Porto 包围盒（41.1395, −8.6911, 41.1864, −8.5521）内生成 160 m 抖动网格，取最大强连通分量，得到 **2 285 节点 / 6 273 有向路段**；按 `primary/secondary/tertiary/residential/living_street` 分配限速。
- **轨迹**：在路网上做"直行偏好"随机游走（82% 概率选夹角 < 45° 的下一段），按段限速 + ±6% 扰动生成 15 s 采样点；原始 GPS 加 σ=2.5 m、截断 ±7 m 的高斯噪声；同时输出精确的 map-matched 真值（段 id、位置比例、路段内行驶距离）。
- **稀疏化**：为每条轨迹预生成 0.1 / 0.3 / 0.5 / 0.7 / 0.9 五组保留索引（`low` 列），`prepare_workspace.py -low_cate k` 选择第 k 组。
- **规模**：train 6 000 / valid 800 / test 800 = **7 600 条**；测试集平均 24.1 点 / 轨迹、346 s / 轨迹；γ=0.1 时平均只剩 **3.8 个**观测点（论文 Porto 平均 40.2 点、4 180 m）。

两套数据集（`porto3` = γ0.1，`porto5` = γ0.3）由**同一 seed=42 生成**，轨迹与路网完全相同，只有稀疏化比例不同，构成受控对比。

---

## 4. 复现流程（可一键重跑）

```powershell
cd D:\fxcar\Documents\TRMMA

# 端到端（数据生成 → 预处理 → MMA 训练/推理 → TRMMA 训练/推理）
.\.venv\Scripts\python.exe -u repro\run_pipeline.py --stage all `
    --tag core01 --city porto3 --low_cate 0 --keep_ratio 0.1 `
    --mma_epochs 20 --trmma_epochs 35

# 推理期消融（源段策略 × 路由规划）
.\.venv\Scripts\python.exe -u repro\run_pipeline.py --stage ablate `
    --tag core01 --city porto3 --keep_ratio 0.1

# 稀疏度复实验（γ=0.3，同一批轨迹）
.\.venv\Scripts\python.exe -u repro\run_pipeline.py --stage all `
    --tag keep03 --city porto5 --low_cate 1 --keep_ratio 0.3 `
    --mma_epochs 20 --trmma_epochs 35

# 线性插值基线 + 汇总
.\.venv\Scripts\python.exe -u repro\run_pipeline.py --stage baseline --tag core01 --city porto3
.\.venv\Scripts\python.exe repro\summarize.py
```

| 阶段 | 耗时（core01） | 产物 |
|---|---|---|
| 数据生成 | 6.3 s | `data/porto3/{map,src}` |
| `prepare_workspace` | 45.3 s | `roadnet/`、`train.pkl`、`valid.pkl`、`test_output.pkl` |
| MMA 训练（20 epoch, batch 256） | 319.8 s（16.0 s/epoch） | `model/TRMMA/porto3/MMA_*` |
| MMA 推理（800 条测试） | 5.8 s | `infer_output.pkl` |
| TRMMA 训练（35 epoch, batch 128） | 520.0 s（14.9 s/epoch） | `model/TRMMA/porto3/TR_*` |
| TRMMA 推理 + 评测 | 12.6 s（含 DA 路由规划；模型前向 1.85 s） | `recovery_output_da_gps2seg.pkl` |

γ=0.3 那次（`keep03`）耗时：数据 6.1 s / 预处理 45.2 s / MMA 训练 411.5 s（20 epoch）/ TRMMA 训练 540.9 s（35 epoch）/ 推理 13.4 s。序列更长，单 epoch 比 γ=0.1 慢约 8%。

软件上的总计算量：core01 约 15 min（MMA 5.3 min + TRMMA 8.7 min）、keep03 约 17 min、4 组推理消融约 2 min、两个基线各 6 s，**整体约 35 min GPU 时间**。

---

## 5. 复现结果

### 5.1 MMA：Map Matching（γ = 0.1）

| Recall | Precision | F1 | Accuracy | 最优 epoch |
|---|---|---|---|---|
| 90.43% | 90.78% | **90.56%** | 90.37% | 19 / 20 |

### 5.2 TRMMA：稀疏轨迹恢复（γ = 0.1，eid=gps2seg，planner=da）

| 方法 | Recall | Precision | F1 | Accuracy | MAE (m) | RMSE (m) |
|---|---|---|---|---|---|---|
| **TRMMA** | **55.40%** | **61.30%** | **57.99%** | **41.11%** | **213.0** | 299.7 |
| 线性插值基线 | 30.45% | 35.75% | 32.36% | 23.57% | 223.3 | 284.5 |
| 差值 | +24.95 | +25.55 | **+25.63** | **+17.54** | −10.3 | +15.2 |

MAE 上 TRMMA 只比线性插值好 10 m，是因为 160 m 网格下"段错一格"就贡献约 160 m 误差，误差被网格粒度主导；段级 F1 的 +25.6 pt 才是真实差距。

---

## 6. 复实验

### 6.1 源段策略 × 路由规划（推理期消融，同一 TRMMA 权重）

| 配置 | Recall | Precision | F1 | Accuracy | MAE (m) |
|---|---|---|---|---|---|
| MMA + DA 路由（= TRMMA 默认） | 55.40% | 61.30% | **57.99%** | **41.11%** | 213.0 |
| MMA + 最短路径（length） | 47.70% | 54.29% | 50.58% | 36.30% | 221.2 |
| MMA + 最快路径（time） | 45.57% | 51.39% | 48.11% | 34.15% | 241.1 |
| 最近路段 + DA 路由（TRMMA-Near） | 55.12% | 60.68% | 57.56% | 40.56% | 212.9 |

两个观察：

1. **DA 路由是 TRMMA 的关键前提**：换成最短/最快路径，F1 掉 7.4 / 9.9 pt，说明"由历史数据学到的路线先验"比几何最短路更能对齐真值路线。
2. **TRMMA-Near 与 TRMMA 几乎持平（−0.55 pt）**，与论文的 TRMMA 57.83% vs TRMMA-Near 47.01%（−10.8 pt）不符。这是数据特性导致的：合成路网段长 160 m、GPS 噪声 σ2.5 m，最近路段几乎总是真值路段，Nearest 策略没有失败空间。也就是说，**该基准无法检验 MMA 相对 Nearest 的增益**，这是本次复现最重要的"未复现点"。

### 6.2 稀疏度复实验（γ = 0.1 vs 0.3，同一批轨迹）

两套 workspace 由同一 seed 生成，仅 `low_cate` 不同：γ=0.1 时平均 3.8 个锚点，γ=0.3 时平均 8.2 个锚点。

| γ | 方法 | Recall | Precision | F1 | Accuracy | MAE (m) | RMSE (m) |
|---|---|---|---|---|---|---|
| 0.1 | TRMMA | 55.40% | 61.30% | 57.99% | 41.11% | 213.0 | 299.7 |
| 0.1 | 线性插值 | 30.45% | 35.75% | 32.36% | 23.57% | 223.3 | 284.5 |
| 0.3 | TRMMA | 77.01% | 83.06% | **79.72%** | **70.37%** | **69.8** | 124.5 |
| 0.3 | 线性插值 | 52.63% | 54.27% | 53.17% | 46.22% | 98.6 | 147.4 |

- TRMMA 相对线性基线的增益在两种稀疏度下都稳定在 **+25 ~ +27 pt F1**，说明增益来自模型而不是"锚点变多"。
- γ=0.3 的 TRMMA（F1 79.72 / Acc 70.37 / MAE 69.8）已经接近论文 PT γ=0.1 的水平（75.87 / 57.83 / 84.1），说明**合成数据的主要损失来自锚点太少**（3.8 个），而不是模型能力。
- 同时 MMA 也从 F1 90.56% 提升到 93.62%，与"观测越密、匹配越准"一致。

---

## 7. 与论文数值对照

论文 Table III（Porto，γ=0.1）与本次复现：

| 指标 | 论文 PT γ=0.1 | 本地 porto3 γ=0.1 | 差异 |
|---|---|---|---|
| TRMMA Recall | 72.07% | 55.40% | −16.7 |
| TRMMA Precision | 80.92% | 61.30% | −19.6 |
| TRMMA F1 | 75.87% | 57.99% | −17.9 |
| TRMMA Accuracy | 57.83% | 41.11% | −16.7 |
| TRMMA MAE | 84.1 m | 213.0 m | +128.9 |
| Linear F1 | 65.83% | 32.36% | −33.5 |
| Linear Accuracy | 39.54% | 23.57% | −16.0 |
| TRMMA − Linear（F1） | +10.0 pt | **+25.6 pt** | 相对增益更大 |

偏差归因（按影响大小排序）：

1. **数据规模**：6 000 训练轨迹 vs 101 万；平均 24.1 点 vs 40.2 点，γ=0.1 只剩 3.8 个锚点，模型几乎没有上下文可学。
2. **路网粒度**：合成网格段长 160 m，是真实 Porto 平均段长的 1.5–3 倍；一个段错位就贡献约 160 m 的 MAE，Accuracy 天花板也被拉低。
3. **路网拓扑**：网格 + 18% 单向，几乎没有真实城市的支路/环岛/高架结构；真实数据里"候选段歧义"是 MMA 的主要难点，合成数据里几乎不存在。
4. **评测口径一致**：本报告全部指标直接复用上游 `utils/evaluation_utils.py`（LCS-based Recall/Precision/F1 + 逐点 Accuracy + 路网距离 MAE/RMSE），未改动，因此数字之间可比。
5. **训练充分度**：TRMMA 最优 epoch = 34/35，验证损失仍在缓慢下降（3.89 → 3.72），**尚未完全收敛**，继续训练预计还有小幅提升。
6. **基线定义差异**：本报告的线性基线是"经纬度直线插值 + 最近路段吸附"，比论文的 Linear（在路网内插值）更弱，所以本地 Linear 只有 32.4% F1（论文 65.8%），这也让 TRMMA 的相对增益被放大（+25.6 pt vs 论文 +10.0 pt）。

论文的效率指标对照（口径不完全相同，仅供参考）：

| 指标 | 论文 PT | 本机 |
|---|---|---|
| TRMMA 训练 / epoch | 5.49 min（101 万条） | 14.9 s（6 000 条） |
| TRMMA 推理（仅前向） | 0.88 s / 1 000 条 | 2.3 s / 1 000 条 |
| TRMMA 推理（端到端，含 DA 路由规划） | — | 15.8 s / 1 000 条 |

---

## 8. 复现判定与证据

| 复现项 | 判定 | 证据 |
|---|---|---|
| 环境搭建（Windows + Py3.12 + torch 2.5.1） | ✅ 通过 | `_setup_torch3.log`、`_setup_deps.log` |
| `prepare_workspace`（建图 + 生成训练样本 + DA 路由统计） | ✅ 通过 | `repro/logs/core01/02_prepare_workspace.log` |
| MMA 训练 / 推理 | ✅ 通过 | `repro/logs/core01/03_train_mma.log`、`04_infer_mma.log` |
| TRMMA 训练 / 推理 / 评测 | ✅ 通过 | `repro/logs/core01/05_train_trmma.log`、`06_infer_trmma.log` |
| 方法排序（TRMMA > 线性插值） | ✅ 通过（+25.6 pt F1） | `repro/results/state_core01.json` |
| 消融排序（DA > length > time） | ✅ 通过 | `repro/logs/core01/08_ablate_*.log` |
| TRMMA-HMM / TRMMA-Near 消融 | ⚠️ 部分（Near 已做，HMM 未做） | 上游未提供 `test_mm_eids.pkl` 的生成脚本；本次补做了 `nn`（`repro/gen_baseline_eids.py`） |
| 论文绝对指标 | ❌ 未复现（数据不同） | §7 |

所有实验状态都记录在 `repro/results/state_<tag>.json`，汇总表可用 `python repro/summarize.py` 重新生成。

---

## 9. 局限与下一步

1. **拿官方数据重跑**：把 OneDrive 的 Porto / Xi'an / Beijing / Chengdu 预处理数据按 `data/<city>/src/traj_train_100|traj_valid|traj_test` 布局放好，`--city` 换成 `porto`（或 `beijing`/`xian`/`chengdu`，均在 `train_*.py` 的 zone 白名单内），其余命令不变。这是把 F1 拉回 75% 量级的最直接路径。
2. **补 HMM 消融**：需要实现一层真实 HMM（发射概率 = 点到段距离，转移概率 = 路网最短路与观测位移之差），生成 `test_mm_eids.pkl` 后即可跑 `--eid_cate mm`。
3. **提高基准真实度**：把网格换成真实 OSM 抽取、把段长分布做到 30–120 m，才能让"候选段歧义"出现，从而检验 MMA 的价值。
4. **训练更充分**：TRMMA 把 epoch 提到 60–80；MMA 可加早停。
5. **scale 到论文规模**：当前 batch 128、num_worker 0 是为 Windows 稳定性做的妥协；在 Linux 上恢复 `num_workers=8`、batch 512 可直接对上论文配置。
