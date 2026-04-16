# Privacy-Preserving Federated Learning With Domain Adaptation

本仓库是对论文《Privacy-Preserving Federated Learning With Domain Adaptation for Multi-Disease Ocular Disease Recognition》的一个复现代码

## 目录

- `configs/`: 训练和测试配置
- `src/data/`: 单眼 CSV / 双眼 xlsx 分离读取、标签处理、5-site 划分
- `src/models/`: ResNet50 骨干、domain confusion 判别器
- `src/training/`: 联邦训练流程
- `src/utils/`: 配置、指标、checkpoint、随机种子
- `train.py`: 训练入口
- `test.py`: 测试入口
- `tools/inspect_dataset.py`: 数据集与站点划分检查

## 安装

```bash
uv sync
source .venv/bin/activate
```

`uv.lock` 已锁定完整依赖版本；PyTorch 固定为 CUDA 12.4 对应的 `torch==2.6.0+cu124` 与 `torchvision==0.21.0+cu124`。

## 使用

先检查数据集与 5-site 划分：

```bash
python tools/inspect_dataset.py --config configs/binocular_8category_resnet50.yaml
```

默认按 OIA-ODIR 官方目录读取数据：

- `Training Set/Images` + `Training Set/Annotation/training annotation (English).xlsx`
- `On-site Test Set/Images` + `On-site Test Set/Annotation/on-site test annotation (English).xlsx`
- `Off-site Test Set/Images` + `Off-site Test Set/Annotation/off-site test annotation (English).xlsx`

其中：

- `binocular` 模式固定使用官方 xlsx 中的 patient-level 标签
- `monocular` 模式固定使用 `Single-eye label/*.csv` 中的 eye-level 标签
- `Single-eye label/*.csv` 是从官方 xlsx 中提取出来的标签

开始训练：

```bash
python train.py --config configs/binocular_8category_resnet50.yaml
```

测试 checkpoint：

```bash
python test.py --config configs/binocular_8category_resnet50.yaml --checkpoint outputs/binocular_8category_resnet50/checkpoint_last.pt
```

如果要指定预测 CSV 的输出目录：

```bash
python test.py \
  --config configs/binocular_8category_resnet50.yaml \
  --checkpoint outputs/binocular_8category_resnet50/checkpoint_last.pt \
  --csv-output-dir outputs/binocular_8category_resnet50/prediction_csvs
```

训练与测试现在默认输出人类可读的日志：

- 训练日志：`outputs/<experiment>/train.log`
- 测试日志：`prediction_csvs/on_site/metrics.log` 与 `prediction_csvs/off_site/metrics.log`
- 预测 CSV：`prediction_csvs/<split>/<model>.csv`

## 当前实现对应的论文要点

- 数据集：`OIA-ODIR`
- 训练集：3500 patients，切成 5 个 local sites
- 测试集：`On-site` 与 `Off-site`
- 骨干：`ResNet50`
- 分类：8 个二分类 head；2-category 时退化为 1 个二分类 head
- 隐私：对本地模型更新加入 Gaussian noise
- 领域适配：
  - 第一步：domain confusion
  - 第二步：6 模型等权投票（1 个 domain adaptive CNN + 5 个 local CNN）

## 论文里没有明确写清、这里做了实现假设的地方

1. 论文没有给出完整训练超参数，这里在 `config` 中提供了可改默认值。
2. 论文没有明确公开 backbone 选择，这里按你的要求默认 `ResNet50`。
3. 论文写了 binocular backbone 用 concat，同时又提到 concat type 为 `outer`，表述略有歧义。
   - 这里默认使用 `concat`
   - 同时保留 `outer` 选项，作为低维 outer-product 融合的近似实现
4. 论文没有给出公开代码里的 2-category 精确定义，这里按 `normal vs abnormal` 实现。
5. `monocular` 模式只读取 `Single-eye label/*.csv`，`binocular` 模式只读取官方 xlsx，二者完全分开，避免标签层级混用。
6. `domain confusion` 阶段当前按你和作者确认后的理解实现：每个 site 上会同时更新该 site 的 `local CNN` 与一份下发过去的 `global CNN` 副本；随后把 5 份更新后的 global 副本再平均，得到唯一的 `domain adaptive CNN`。
7. `multi-expert learning` 当前按固定投票实现，不额外训练新网络：最终输出由 `1 个 domain adaptive CNN + 5 个 local CNN` 做等权平均。
8. 论文作者确认采用 ODIR 官方评估方式；八分类时统一输出 `Kappa`、`Official-F1`、`AUC`、`Final Score`，并同时输出类别平均与各类别的 `AUC/F1`。
9. `monocular` 模式使用 `Single-eye label/*.csv` 的 eye-level 真值，直接按单眼样本预测计算指标，不再把同一 patient 的左右眼结果聚合为病例级结果。
10. 测试结果里会分开展示这些块：
   - `federated_global_cnn`: 联邦平均得到的全局模型
   - `domain_adaptive_cnn`: 经过 domain confusion 后再聚合得到的全局模型
   - `local_cnns/site_i`: 每个 site 对应的 local 模型
   - `final_output_vote`: 上述 6 个模型的等权平均投票
11. 训练阶段会在每个 federated round 聚合后，对 `on_site` 与 `off_site` 都做完整测试；八分类用 `Final Score` 的 `(on_site + off_site) / 2` 选出最佳 federated global model，双类别用 `Macro-F1` 的均值选优；之后的 `domain confusion` 从这份最佳 global model 出发。

## 配置切换示例

- `data.input_mode`: `monocular` / `binocular`
- `task.name`: `eight_category` / `two_category`
- `model.fusion`: `concat` / `sum` / `mul` / `outer`
- `privacy.enabled`: `true` / `false`
- `train.mixed_precision`: `true` / `false`，默认 `true`，仅在 CUDA 上生效
- `domain_adaptation.domain_confusion.enabled`: `true` / `false`
- `domain_adaptation.multi_expert.enabled`: `true` / `false`
- `domain_adaptation.multi_expert.strategy`: 当前支持 `mean`

默认配置里 `privacy.enabled: false`，也就是默认不启用高斯差分隐私噪声；需要时再手动打开。
