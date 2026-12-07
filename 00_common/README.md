# GeoFlow KITTI 复现 + IRS 迭代验证（Lambda 单卡 A100）

官方代码固定在 commit `a2bff68`，**官方文件一行不改**；我们的脚本只 import 官方的 `kitti.data / engine / losses / models`。

## 文件
| 文件 | 作用 |
|---|---|
| `env.sh` | 路径：`~/CVL`（NFS）、`~/CVL/KITTI`（数据）、venv、缓存、结果目录 `~/CVL/geoflow_kitti_runs` |
| `setup.sh` | 克隆官方仓库并 checkout 固定 commit；建 venv；按官方 `requirements.txt` 安装；下载 EfficientNet-B0 预训练权重 |
| `check_data.py` | 检查三个 split 的每一帧所需文件都存在（satmap / image_02 / oxts / calib） |
| `stage_data.sh` | 把数据从 NFS 复制到实例本地盘（训练 200 epoch 要读约 400 万次图） |
| `probe_batch.py` | 实测 A100 显存，找出不爆显存的 batch |
| `train_repro.py` | 训练：官方训练循环 + 可选梯度累积 + 断点续训 |
| `eval_irs.py` | 评估：迭代是否真的有用（见下） |
| `run_all.sh` | 一键串起全部步骤；`make_report.py` 汇总成 REPORT.md |

## 训练设置（补充材料 Sec. A）
EfficientNet-B0 ×2（ImageNet 预训练），200 epoch，AdamW，batch **80**，weight decay 1e-2，backbone lr 1e-4 / 其余 1e-3，
地面图 256×1024，卫星图 512×512，q0 在 [-1,1]² 均匀采样。代码里另有：余弦退火（按 epoch）、梯度裁剪 1.0、光度增强
（README 的 `--use-augmentation`）、FP32、seed 42、best.pth 按训练 loss 选（没有验证集）。这些都保留。

和官方的差别（都写进 `config.json`）：
- batch：官方代码默认 128，论文说 80，我们用 **80**。
- 显存：`probe_batch.py` 在 80 的约数里找最大可行 micro-batch（峰值显存 < 85%）。80 放不下时用**梯度累积**凑满 80：
  每个 micro-batch 的 loss 按样本数加权，优化器每步看到的 loss 和一次 batch 80 完全相同（唯一的差别是 BatchNorm 统计量按
  micro-batch 计算）。如果想直接把 batch 改小、不做累积：`PLAIN=1`（取不超过 80 的最大 8 的倍数，学习率不变）。
- `cudnn.benchmark=True`（只影响速度）；断点续训、`MAX_HOURS` 预算、计时日志。

## 迭代是否有用：`eval_irs.py` 测什么
f_vis 不依赖假设 q，所以每对图只提一次特征，每轮只重跑坐标 MLP + 两个 head（脚本会在第一个 batch 数值验证这和完整
forward 一致）。在 test1（同区域）和 test2（跨区域）上，对 best.pth 和 last.pth：
1. **步长 α ∈ {0.5（官方代码）, 1.0（论文 Eq. 12）} × 起点数 N ∈ {1,2,5,10,20} × 轮数 R = 0…10**，3 组随机起点；
   起点嵌套且在各配置间共享，所以比较是配对的。
2. **常数目标模型**：如果一步隐含目标 ĝ(q) = q + exp(μ_r)·μ_dir 与 q 无关，半步迭代会走 q_R = c + 0.5^R (q0 − c)。把这条
   合成轨迹和真实 α = 0.5 轨迹对比：两者一致，就说明官方代码的 "R 越大越好" 只是半步在收敛，而不是迭代在精修。
3. **场诊断**：21×21 网格起点上 ĝ(q) 的离散程度；单步误差、步长/真实距离、方向准确率随起点距离的变化。
4. **配对对比 + 95% CI**（按样本、按 drive 两种 bootstrap）：α=0.5 下 R1 vs R5；α=1 下 R1 vs R5；单个全步 vs 官方默认；
   N1 vs N10；真实轨迹 vs 常数目标模型；中心起点 vs 随机起点。
5. 另外用**未改动的官方 `kitti.eval`** 跑一次 best.pth（N10 R5），核对我们的评估器复现官方数字。

判读：只有当 (i) α=1 时 R5 显著好于 R1，并且 (ii) α=0.5 的真实轨迹明显好于常数目标模型时，才能说迭代真的有用。

## 用法（在 Lambda 实例上）
```bash
cd ~/CVL && unzip geoflow_kitti_repro.zip && cd geoflow_kitti_repro
bash setup.sh                      # 一次性，约 5 分钟
tmux new -s geoflow
SMOKE=1 bash run_all.sh            # 先跑约 10 分钟的冒烟测试（400 对训练 2 epoch，200 对评估）
bash run_all.sh                    # 正式：训练 200 epoch + 全部评估 + 打包结果
```
可选环境变量：`PLAIN=1`、`MICRO=40`（跳过探测）、`MAX_HOURS=8`（到时干净停下，重跑同一命令即续训）、`LOCAL_DATA=0`、
`NUM_WORKERS=24`。结果：`~/CVL/geoflow_kitti_runs/<run>/REPORT.md` 和 `~/CVL/geoflow_kitti_results_*.tgz`。

## 读出 / 候选位置匹配轮（G0 / G1 / G2）：`run_g.sh`
起点 = 完整模型 `epoch_050.pth`（没有则 `best.pth`，记录在 `start_checkpoint.txt`）。官方代码不改（`official_code.diff` 应为空）。
- G0：原结构继续训练；G1：交叉注意力输出按地面宽度 4 等分平均，`f = f0 + W·concat`，W 零初始化（65,536 参数，训练前验证与 G0 预测一致）；
  G2：G1 + 候选位置匹配辅助损失（地面 4 条带描述子 vs 航拍 16×16 网格描述子，τ=0.1，σ=1 格高斯软标签，λ 首个 epoch 0→0.1）。
- 第一阶段：三组各 5 epoch，骨干全冻结，原参数 1e-5 / 新参数 1e-4，恒定 LR；按 test2（开发集）drive 等权平均误差选 G1/G2（差 <1% 选 G1）。
- 第二阶段：G0 与入选变体各 10 epoch，解冻两骨干最后一个 MBConv stage（blocks.6），骨干 5e-6 / 原 1e-5 / 新 1e-4，余弦衰减到 0.1×。
- 共同：AdamW(0.9, 0.999, 1e-8, wd 1e-4，bias/归一化参数无 wd)，裁剪 1.0，FP32，batch 80 = 4×20，seed 42（新模块初始化不动随机流），骨干 BN 统计冻结。
- 评估：训练前、两阶段末；IRS α0.5 N10 R5，推理 seed 0；test1/test2 mean/median/P90、横纵向 mean 与 R@1m、逐 drive、drive 等权、相对同阶段 G0 的配对差。
```bash
SMOKE=1 bash run_g.sh     # ~10 分钟流程检查
bash run_g.sh             # 正式，约 2.5–3 小时
```

## 纵向残差校正轮（C0 / O1 / C1 / C2）：`run_calib.sh`
冻结 GeoFlow（best.pth, α0.5 N10 R5 seed 0），只训练校正头：一次缓存 f_vis、stride-16 航拍/地面特征和 p0，C1/C2 各 15 epoch。
```bash
SMOKE=1 bash run_calib.sh   # ~10 分钟
bash run_calib.sh           # 正式
```

## 纵向校正第二轮：C3 local-only（`run_calib_c3.sh`）
复用 calib_round1 的缓存、source split、C1/C2 头；只训练 C3（C2 的局部分支，读出只用 local_2496 + mask_39，无 f_vis、无 c/20）。
从未训练的 seed-42 C2 初始化。诊断 A：跨 drive 地面特征替换；诊断 B：固定中心 p0 + t·u（t = -10, 0, +10 m）。
```bash
SMOKE=1 bash run_calib_c3.sh   # 用 smoke_calib 的结果，2 epoch
bash run_calib_c3.sh           # 正式
```

## D1：dense heatmap 头 + 沿路时序一致性（`run_d.sh`）
4 个 arm（A0 原头 / A1 dense / A2 dense+时序 / A3 原头+时序）均从 epoch_050.pth 起训，只用 source_train drives，
按 source_val 2D 均值选 checkpoint；推理严格单帧。
```bash
SMOKE=1 bash run_d.sh   # 每个 arm 20 步 + 200 样本评估，给出时间预估
bash run_d.sh           # 正式（预估超过 8 GPU 小时会停下；FORCE=1 或 EPOCHS=n 覆盖）
```

## M1：地面视角遮挡自蒸馏（`run_m.sh`）
M1（FoV 遮挡，仅 GT）、M2（FoV 遮挡 + EMA 教师蒸馏）、M3（下半部遮挡 + 蒸馏）；对照 A0 直接复用 d1_round1。
```bash
SMOKE=1 bash run_m.sh   # 每个 arm 20 步 + 200 样本评估 + 时间预估
bash run_m.sh           # 正式（预估训练 > 5.2 h 时所有 arm 停在 epoch 25，学习率日程不变）
```

## O1：OSM 栅格通道（`run_o.sh`）
O1（RGB+OSM）、O2（仅 OSM）、O3（RGB+OSM + 模态 dropout）；对照 A0 复用 d1_round1。OSM 解析使用 vendor/ 中的 OrienterNet maploc.osm（含许可）。
```bash
SMOKE=1 bash run_o.sh   # OSM 下载 + 栅格化 + 检查 + 每个 arm 20 步 + 200 样本评估
bash run_o.sh           # 正式
```
