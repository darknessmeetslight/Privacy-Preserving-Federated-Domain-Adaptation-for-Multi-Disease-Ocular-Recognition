# Privacy-Preserving Federated Learning With Domain Adaptation

本仓库是对论文《Privacy-Preserving Federated Learning With Domain Adaptation for Multi-Disease Ocular Disease Recognition》的一个复现代码

## 当前分支目的

当前分支 `exp/Federated-local-test` 的目的不是维护论文原始复现实验，而是基于现有单眼联邦框架，增加一套“本地测试集下发到各个 local site”的实验代码，用来评估个性化联邦学习设定下的方法效果。

这个分支的核心实验目标是：

- 单眼模式下，将 `train + on-site test + off-site test` 的单眼 CSV 标签读取后合并，但不修改原始 CSV 文件
- 按 patient 维度划分 5 个 local sites，保证同一病人的左右眼始终落在同一个 local 中
- 在每个 local 内继续划分 `train/test`，并保证本地测试集里的左右眼可以成对聚合到 patient-level
- 分别评估 `local_i`、`global`、`vote(local_i + global)` 在 `site_i/test` 上的表现
- 再将 5 个 local 的测试集汇总，评估 `federated_global_cnn` 与 `domain_adaptive_cnn + 5 个 local CNN` 的总体效果
- 同时输出作者指标、patient 聚合指标和 single-eye 指标

因此：

- `master` 分支应继续作为论文复现主线
- 当前分支用于本地 test / 个性化联邦实验，不与主线实验逻辑混用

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
python tools/inspect_dataset.py --config configs/binocular_8category_patient_author_metric_resnet50.yaml
```

默认按 OIA-ODIR 官方目录读取数据：

- `Training Set/Images` + `Training Set/Annotation/training annotation (English).xlsx`
- `On-site Test Set/Images` + `On-site Test Set/Annotation/on-site test annotation (English).xlsx`
- `Off-site Test Set/Images` + `Off-site Test Set/Annotation/off-site test annotation (English).xlsx`

其中：

- `binocular` 模式固定使用官方 xlsx 中的 patient-level 标签
- `monocular` 模式固定使用 `Single-eye label/*.csv` 中的 eye-level 标签
- `Single-eye label/*.csv` 是从官方 xlsx 中提取出来的单眼类别标签

开始训练：

```bash
python train.py --config configs/binocular_8category_patient_author_metric_resnet50.yaml
```

测试 checkpoint：

```bash
python test.py --config configs/binocular_8category_patient_author_metric_resnet50.yaml --checkpoint outputs/binocular_8category_patient_author_metric_resnet50/checkpoint_last.pt
```

如果要指定预测 CSV 的输出目录：

```bash
python test.py \
  --config configs/binocular_8category_patient_author_metric_resnet50.yaml \
  --checkpoint outputs/binocular_8category_patient_author_metric_resnet50/checkpoint_last.pt \
  --csv-output-dir outputs/binocular_8category_patient_author_metric_resnet50/prediction_csvs
```

训练与测试现在默认输出人类可读的日志：

- 训练日志：`outputs/<experiment>/train.log`
- 测试日志：`prediction_csvs/on_site/metrics.log` 与 `prediction_csvs/off_site/metrics.log`
- 预测 CSV：`prediction_csvs/<split>/<model>.csv`

## 七个实验与指标

本项目提供七个默认实验配置：

| 配置 | 输入层级 | 任务 | 标签来源 | 指标计算 |
| --- | --- | --- | --- | --- |
| `configs/binocular_8category_patient_author_metric_resnet50.yaml` | 双眼病例级 | 八类别 | 官方 xlsx 的 patient-level 标签 | 使用论文作者计算指标方法：`Kappa`、`Official-F1`、`AUC`、`Final Score`，同时输出类别平均和各类别 `AUC/F1` |
| `configs/monocular_8category_author_metric_resnet50.yaml` | 单眼样本级 | 八类别 | `Single-eye label/*.csv` 的 eye-level 标签 | 使用论文作者计算指标方法，但直接在单眼样本上计算，不把同一 patient 的左右眼预测聚合 |
| `configs/binocular_2category_resnet50.yaml` | 双眼病例级 | 双类别 | 官方 xlsx 标签转换出的 `abnormal` | 只计算 `F1` 和 `AUC`，同时输出类别平均和 `abnormal` 类别的 `AUC/F1` |
| `configs/monocular_2category_resnet50.yaml` | 单眼样本级 | 双类别 | `Single-eye label/*.csv` 标签转换出的 `abnormal` | 只计算 `F1` 和 `AUC`，同时输出类别平均和 `abnormal` 类别的 `AUC/F1` |
| `configs/monocular_8category_patient_author_metric_resnet50.yaml` | 单眼聚合到病例级 | 八类别 | `Single-eye label/*.csv` 的 eye-level 标签聚合成 patient-level 标签 | 先按左右眼概率聚合成病例级，再使用论文作者计算指标方法 |
| `configs/binocular_2category_patient_author_metric_resnet50.yaml` | 双眼病例级 | 双类别 | 官方 xlsx 标签转换出的 `normal/abnormal` | 将双分类整理成 `normal/abnormal` 两列，再使用论文作者计算指标方法 |
| `configs/monocular_2category_patient_author_metric_resnet50.yaml` | 单眼聚合到病例级 | 双类别 | `Single-eye label/*.csv` 标签聚合成 patient-level `normal/abnormal` | 先按左右眼概率聚合成病例级，再整理成 `normal/abnormal` 两列并使用论文作者计算指标方法 |

八类别实验的论文作者计算指标方法会把 `N, D, G, C, A, H, M, O` 八个标签整体展开后计算 `Kappa`、`Official-F1` 和 `AUC`，并用三者平均得到 `Final Score`。此外还会逐类别计算 `AUC/F1`，再给出类别平均 `Macro-AUC/Macro-F1`。

默认单眼实验不会做病例级聚合。每张单眼图像都有自己的真实标签，评估时直接使用该单眼样本的预测和真实标签计算上述指标。启用 `eval.aggregate_monocular_to_patient: true` 时，测试阶段会按 `id_left` / `id_right` 配对左右眼，把单眼结果聚合成病例级后再计算指标；如果某个病例左右眼不匹配，则该病例不参与计算。

默认双类别实验不使用八类别的 `Kappa` 和 `Final Score`。`abnormal` 的定义是：只要八类别标签中除 `N` 以外任意疾病类为阳性，就视为 `abnormal=1`；否则为 `0`。

启用 `eval.use_author_metric_for_binary: true` 时，双类别会被整理成 `normal/abnormal` 两列，再使用论文作者计算指标方法输出 `Kappa`、`Official-F1`、`AUC`、`Final Score`。未启用时，双类别只输出 `F1` 和 `AUC`。

单眼聚合使用概率方式：`N` 类使用左右眼正常概率相乘，疾病类或 `abnormal` 使用概率 OR，即 `1 - (1 - p_left) * (1 - p_right)`。聚合后导出的预测 CSV 是病例级 CSV。

后面三个实验只改变评估口径，不改变模型训练方式。`monocular_8category_patient_author_metric_resnet50` 和 `monocular_2category_patient_author_metric_resnet50` 因为需要把单眼预测聚合成病例级结果，所以开启 `eval.aggregate_monocular_to_patient: true`。`binocular_2category_patient_author_metric_resnet50` 和 `monocular_2category_patient_author_metric_resnet50` 因为需要把双类别的 `abnormal` 输出整理成 `normal/abnormal` 两列，再使用论文作者计算指标方法，所以开启 `eval.use_author_metric_for_binary: true`。

## 当前实现对应的论文要点

- 数据集：`OIA-ODIR`
- 训练集：3500 patients，切成 5 个 local sites
- 测试集：`On-site` 与 `Off-site`
- 骨干：`ResNet50`
- 分类：8 个二分类 head；2-category 时退化为 1 个二分类 head
- 隐私：对本地模型更新加入 Gaussian noise
- 领域适配：
  - 第一步：domain confusion
  - 第二步：Milti-expert learning

## 论文里没有明确写清、这里做了实现假设的地方

1. 论文没有给出完整训练超参数，这里在 `config` 中提供了可改默认值。
2. 论文没有给出公开代码里的 2-category 精确定义，这里按 `normal vs abnormal` 实现。
3. `monocular` 模式只读取 `Single-eye label/*.csv`，`binocular` 模式只读取官方 xlsx，二者完全分开，避免标签层级混用。
4. `domain confusion` 阶段：每个 site 上会同时更新该 site 的 `local CNN` 与一份下发过去的 `global CNN` 副本；随后把 5 份更新后的 global 副本再平均，得到唯一的 `domain adaptive CNN`。
5. `multi-expert learning` 当前简化逻辑，按固定投票实现，不额外训练新网络：最终输出由 `1 个 domain adaptive CNN + 5 个 local CNN` 做等权平均。
6. 八分类时使用论文作者计算指标方法，统一输出 `Kappa`、`Official-F1`、`AUC`、`Final Score`，并同时输出类别平均与各类别的 `AUC/F1`。
7. `monocular` 模式默认使用 `Single-eye label/*.csv` 的 eye-level 真值直接计算指标；如果启用 `eval.aggregate_monocular_to_patient`，则先把左右眼结果聚合成病例级再计算指标。
8. 测试结果里会分开展示这些块：
   - `federated_global_cnn`: 联邦平均得到的全局模型
   - `domain_adaptive_cnn`: 经过 domain confusion 后再聚合得到的全局模型
   - `local_cnns/site_i`: 每个 site 对应的 local 模型
   - `final_output_vote`: 上述 6 个模型的等权平均投票
9. 训练阶段会在每个 federated round 聚合后，对 `on_site` 与 `off_site` 都做完整测试；有 `Final Score` 的配置用 `Final Score` 的 `(on_site + off_site) / 2` 选出最佳 federated global model，否则用 `Macro-F1` 的均值选优；之后的 `domain confusion` 从这份最佳 global model 出发。

## 配置切换示例

- `data.input_mode`: `monocular` / `binocular`
- `task.name`: `eight_category` / `two_category`
- `model.fusion`: `concat` / `sum` / `mul` / `outer`
- `privacy.enabled`: `true` / `false`
- `eval.threshold`: 二分类概率阈值；大于该值判为正类
- `eval.use_author_metric_for_binary`: 双类别是否整理成 `normal/abnormal` 两列并使用论文作者计算指标方法
- `eval.aggregate_monocular_to_patient`: 单眼评估时是否把左右眼聚合成病例级后再计算指标
- `train.mixed_precision`: `true` / `false`，默认 `true`，仅在 CUDA 上生效
- `domain_adaptation.domain_confusion.enabled`: `true` / `false`
- `domain_adaptation.multi_expert.enabled`: `true` / `false`
- `domain_adaptation.multi_expert.strategy`: 当前支持 `mean`

默认配置里 `privacy.enabled: false`，也就是默认不启用高斯差分隐私噪声；需要时再手动打开。
