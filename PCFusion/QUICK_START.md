# PCFusion 快速启动指南 (Quick Start)

## 环境准备

```bash
pip install torch torchvision numpy pillow tqdm einops opencv-python \
            scipy scikit-learn scikit-image hydra-core tensorboardX
python -c "import torch; print(f'PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}')"
```

仅 `--use_phys 0` 对照分支需要：

```bash
pip install open_clip_torch==2.24.0 pyyaml
```

## 一、训练

只有两种体制，一个 campaign 里必须二选一、不能混：

| | 从零训练（默认方法推荐） | 微调（官方权重基础上） |
|---|---|---|
| 命令 | `--from_scratch` | 默认（不传 `--from_scratch`） |
| 初始权重 | 随机 | `--init_ckpt CHECKPOINT/best_model_1.pth` |
| lr_backbone | 1e-4（官方配方） | 1e-5 |
| 冻结阶段 | 无 | 前 10 轮只训门控 |
| 需要官方权重？ | **不需要** | **必须要**（缺失会直接报错） |

```bash
# 从零训练完整模型（AIP + CIG(+MSFD+CEC) + CCDL 全部默认开启）
python train_pcfusion.py --from_scratch --epoch 120

# 微调（需先放好 CHECKPOINT/best_model_1.pth）
python train_pcfusion.py --epoch 120

# 快速冒烟：2 epoch 验证代码能跑通
python train_pcfusion.py --epoch 2 --val_every 1 --save_every 1
```

⚠️ **验证集不能是测试集**：`--val_ir` / `--val_vi` 默认指向 MSRS test，
`causalfuse_bestval.pth` 会按这两个目录选模型，等于用测试集挑 checkpoint。
正式训练必须传一个与测试集不相交的 holdout：

```bash
python train_pcfusion.py --from_scratch --epoch 120 \
    --val_ir assets/data/MSRS/val/ir --val_vi assets/data/MSRS/val/vi
```

## 二、推理

```bash
python infer_pcfusion.py --ckpt savePTH_causal/causalfuse_bestval.pth \
    --out OUTPUT/msrs \
    --ir_path assets/data/MSRS/test/ir --vi_path assets/data/MSRS/test/vi
```

参数名是 `--ckpt`，不是 `--checkpoint`。推理时不要传 `--ccdl_*` 或 `*_ratio`
这类训练期参数——`infer_pcfusion.py` 只接受推理期开关
（`use_cig / freq_decouple / hf_consistent / hf_threshold / use_hof / use_cec / use_phys`）。

## 三、输出文件说明

```
savePTH_causal/
├── causalfuse_ep60.pth          # 第60 epoch 快照
├── causalfuse_bestval.pth       # 验证集最优模型
└── causalfuse_ep120.pth         # 最终 epoch 快照

log/
└── CausalFuse_YYYYMMDD_HHMMSS/
    ├── loss/total               # 总损失
    ├── loss/ccdl                # CCDL 损失
    ├── loss/interv              # 干预损失
    └── gate/roles               # 门控角色分布
```

## 四、核心参数速查表

| 参数 | 默认值 | 含义 | 说明 |
|-----|-------|------|------|
| `--epoch` | 120 | 训练轮数 | 必须 ≥ 80，否则干预损失永不生效 |
| `--init_ckpt` | CHECKPOINT/best_model_1.pth | 微调初始权重 | **缺失会直接报错**（不再静默随机初始化） |
| `--allow_missing_init` | 0 | 允许缺失初始权重 | 1=退化为随机初始化并打印警告，结果不可与微调对比 |
| `--from_scratch` | — | 从零训练 | 自动清空 init_ckpt、freeze=0、lr_backbone=1e-4 |
| `--freeze_epochs` | 10 | 只训门控的冻结轮数 | 无门控参数时自动跳过 |
| `--interv_start_epoch` | 80 | 干预损失起始轮 | **`--epoch` 必须 ≥ 该值** |
| `--val_start` | 80 | bestval 追踪起始轮 | 会被 clamp 到 `--epoch` |
| `--save_start` / `--save_every` | 60 / 10 | 周期存档策略 | 默认写 60,70,…,120 共 7 个快照 |
| `--save_improved` | 0 | 训练损失改善也存档 | 默认关；开则从零训练时几乎每轮写盘，淹没阶梯快照 |
| `--keep_latest` | 1 | 滚动保留最新权重 | 维护 `causalfuse_latest.pth`（每轮覆盖） |
| `--batch_size` | 1 | 批次大小 | 命令行默认 1 |
| `--lr_gate` | 1e-4 | 门控学习率 | 门控参数专用 |
| `--lr_backbone` | 1e-5 | 骨干学习率 | 骨干参数专用 |
| `--use_cig` | 1 | **CIG** 因果干预门控 | 0=退回官方 CSAF 通路 |
| `--freq_decouple` | 1 | **MSFD** 频率解耦 | 0=高频旁路整条消失；仅在 `use_cig=1` 时有效 |
| `--hf_threshold` | 1 | MSFD 能量阈值门控 | 0=保留旁路但改纯逐像素取强 |
| `--hf_consistent` | 0 | 高频符号一致性过滤 | Nabf>0.035 时打开 |
| `--use_hof` | 1 | **HOF** 高阶融合算子 | 0=退回一阶 concat+1×1 |
| `--use_cec` | 1 | **CEC** 输出侧纹理补偿 | 0=关 |
| `--cec_energy_penalty` | 0.05 | CEC 注入能量 L2 惩罚 | 0=关；抑制平坦区噪声过锐化 |
| `--use_phys` | 1 | **AIP** 解析成像先验 | 0=DINO/CLIP 768 维语义先验（需 open_clip + ckpt） |
| `--scale_preserve` | 1.0 | CSAF 输出尺度重对齐 | 0=关，训练不稳时降到 0.5 |
| `--assoc_alpha` / `--anchor_bias` / `--min_inject` | 0.5 / 2.0 / 0.2 | 门控权重重平衡 | 影响推理行为，已写入 ckpt 的 cig_config |
| `--gate_bias_post_tau` | 1 | 先验加在温度之后 | 0=旧行为（tau→0.1 时退化为全 anchor） |
| `--ccdl_ratio` | **0.8** | **CCDL** 损失权重 | 0=关闭；0.5 是旧默认 |
| `--ccdl_temperature` | **0.1** | InfoNCE 温度 | 越小对比越尖锐；0.07 是旧默认 |
| `--ccdl_sd_weight` | **0.6** | CCDL-SD 分支权重 | 0.3 是旧默认 |
| `--ccdl_energy_ratio` / `--ccdl_energy_weight` | 1.2 / 1.0 | 高频能量铰链 ρ 与权重 | 权重 0=关 |
| `--ccdl_proj_dim` | 128 | 投影头维度 | 0=无投影 |
| `--ccdl_use_laplacian` | 0 | 用 Laplacian 替代 Sobel | 1=换算子 |
| `--ccdl_kernel_size` | 9 | CCDL-SD 局部 std 核 | — |
| `--ccdl_legacy_select` | 0 | 旧的正样本选择 | 仅用于历史对照 |
| `--lambda_interv` / `--lambda_sparse` | 0.02 / 0.01 | 干预损失 / 门控熵权重 | **`--epoch < interv_start_epoch` 时前者是空操作** |
| `--do_p` / `--degrade_p` | 0.3 / 0.2 | 干预概率 / 退化增强概率 | `degrade_p=0` 即关掉反事实增强 |
| `--grad_ratio` / `--int_ratio` | 20.0 / 5.5 | 梯度 / 强度损失权重 | 驱动 SF·AG·EI / 压低 MSE |
| `--contrast_ratio` / `--sharp_ratio` | 3.5 / 2.5 | 局部对比度 / 锐度匹配损失 | 驱动 SD·EN / SF·AG |
| `--global_ratio` / `--global_scale` | 2.5 / 1.3 | 全图 std 铰链权重 / 目标倍数 | 驱动 SD |
| `--num_workers` | 8 | DataLoader 进程数 | 按 CPU 核数调 |
| `--amp` | 0 | 前向混合精度 | 1=bf16/fp16（损失仍 fp32） |
| `--seed` | 3407 | 随机种子 | — |

## 五、常见问题

**Q: 报错 `--init_ckpt ... does not exist`？**
A: 这是故意的。权重缺失以前会静默退化成随机初始化，而随机初始化 +
`lr_backbone=1e-5` + 10 epoch 冻结是完全不同的训练体制。三种修法：放好
`CHECKPOINT/best_model_1.pth` / 传 `--init_ckpt <你的.pth>` / 传 `--from_scratch`
从头训（所有 run 必须一致）。

**Q: "去掉干预损失"那一行和完整模型一模一样？**
A: `--epoch < interv_start_epoch(80)` 时干预损失从未激活，`--lambda_interv 0`
是空操作。要么把 `--epoch` 提到 ≥ 80，要么降低 `--interv_start_epoch`。

**Q: 报 `AttributeError: 'Namespace' object has no attribute 'xxx'`？**
A: 脚本读了 `args.xxx` 但 `parse_args()` 没声明它。这是静态可查的错误，
直接比对 `args.*` 读取与 `add_argument` 声明即可。

**Q: `--val_ir` / `--val_vi` 该指向哪？**
A: **绝不能指向测试集**，见第一节。

**Q: 因果图文件不存在会怎样？**
A: 不会崩。CIG 门控的 `e_causal` 从中性先验 0.5 开始，
`ir_det_strength` 取 0.5；`e_causal` 完全从数据学得。

**Q: 显存不够 / 训练不稳？**
A: 降 `--batch_size` 或 `--num_workers`；训练不稳时降 `--ccdl_ratio`
（如 0.3）、增大 `--ccdl_temperature`（如 0.15）、或把 `--scale_preserve` 降到 0.5。

**Q: 如何用自己的数据集？**
A: `--train_ir/--train_vi`、`--test_ir/--test_vi`、`--val_ir/--val_vi` 分别指向
训练/测试/验证集。注意 `Fusion_dataset('train')` 目前把路径写死为
`assets/data/MSRS/train/{ir,vi}`，换数据集需要改 `fusion_dataset.py`。

**Q: CCDL loss 为 0？**
A: 检查 `--ccdl_ratio` 是否 > 0，确认日志打印了 `[ccdl] enabled`。

**Q: 如何恢复训练？**
A: `--init_ckpt savePTH_causal/causalfuse_ep60.pth`。`_load_state_dict_safe`
会按 shape 过滤不匹配的键。
