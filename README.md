# FinalMLP：推荐系统点击率预测复现与对比实验

> 机器学习理论课期末大作业 · 第 11 小组  
> 复现论文：**FinalMLP: An Enhanced Two-Stream MLP Model for CTR Prediction** (AAAI 2023)

本项目面向推荐系统的点击率（Click-Through Rate, CTR）预测任务，复现 FinalMLP，并与 DeepFM、DCN 进行对比。以课程指定的 ReChorus 2.0 为主要实验框架，同时在 FuxiCTR 上复现原论文对应数据集的实验，考察模型预测性能、训练效率及泛化表现。

**实验规模：2 个框架、4 个数据集、3 种模型，共 12 组实验。**

## 1. 模型与方法

FinalMLP 的核心是双流 MLP，而非依赖 FM 或 Cross Network 作为主交互分支：

- **流特定特征选择（Stream-Specific Feature Selection）**：根据不同条件生成门控权重，对输入 Embedding 进行软重加权，使两条流学习不同的特征组合。
- **双流特征学习（Two-Stream MLP）**：通过两个独立 MLP 学习非线性特征关系。
- **双线性交互融合（Bilinear Fusion）**：结合两条流的线性输出与乘性交互；多头配置将输出划分为对应子空间，以减少交互参数量。

```mermaid
flowchart TD
    A[用户、物品与上下文特征] --> B[Embedding]
    B --> C[流特定特征选择 1]
    B --> D[流特定特征选择 2]
    C --> E[MLP 1]
    D --> F[MLP 2]
    E --> G[双线性交互融合]
    F --> G
    G --> H[Sigmoid / CTR 预测]
```

对比模型：DeepFM 结合 FM 二阶显式交互与深层隐式交互；DCN 结合 Cross Network 的显式高阶交互与 DNN。项目基于公开实现完成复现与数据适配，不宣称提出新的网络结构。

## 2. 实验设计

| 实验部分 | 框架 | 数据集 | 模型 |
| --- | --- | --- | --- |
| 主实验 | ReChorus 2.0 | MovieLens-1M、MIND-Small | FinalMLP、DeepFM、DCN |
| 补充实验 | FuxiCTR | Frappe_x1、MovieLensLatest_x1 | FinalMLP、DeepFM、DCN |

### 数据集规模

下表为本次实验使用的数据划分样本数，而非数据集原始发布版本的全部记录数。

| 数据集 | Train | Dev/Valid | Test | 总样本数 |
| --- | ---: | ---: | ---: | ---: |
| MovieLens-1M | 983,836 | 5,190 | 5,176 | 994,202 |
| MIND-Small | 3,616,322 | 103,497 | 73,897 | 3,793,716 |
| Frappe_x1 | 202,027 | 57,722 | 28,860 | 288,609 |
| MovieLensLatest_x1 | 1,404,801 | 401,372 | 200,686 | 2,006,859 |

MovieLens-1M 为评分衍生的二分类任务；MIND-Small 为真实新闻曝光点击预测，训练、验证和测试的正例比例分别为 4.41%、4.05%、2.91%。MIND-Small 采用官方小规模原始数据，适配 ReChorus 的 MIND-Large 预处理流程，并非直接使用 MIND-Large 的官方划分。

### 评价指标

- **AUC ↑**：衡量正负样本的排序能力，越高越好。
- **LogLoss ↓**：衡量预测概率与真实标签的二元交叉熵，越低越好。
- **训练耗时**：训练循环的墙钟时间，包含训练过程中的验证、早停与保存模型等开销；并非纯 GPU 前向时间。

## 3. 环境与代码组织

### 实验环境

| 项目 | ReChorus 主实验 | FuxiCTR 补充实验 |
| --- | --- | --- |
| GPU | Tesla V100S-PCIE-32GB | NVIDIA V100 32GB |
| Python | 3.12.3 | 以各实际运行环境为准 |
| PyTorch | 2.5.1+cu121 | PyTorch |
| 框架版本 | ReChorus 2.0 | FinalMLP: 2.0.1；DeepFM / DCN: 2.3.9 |
| 随机种子 | 2021 | 2021 |
| 优化器 | Adam | Adam |
| Batch size | 1024 | 4096 |
| 最大训练轮数 | 100 | 100 |
| 早停耐心值 | 10 | 2 |
| 模型选择 | 验证 AUC 最优 | 验证 AUC 最优 |

两套 FuxiCTR 版本不同，建议使用独立的依赖环境，或分别在对应运行目录中核对版本后执行，避免直接升级导致旧接口不兼容。CUDA 版 PyTorch 按机器驱动选择，优先沿用原实验版本；不要在已能运行的 GPU 环境中盲目重装 PyTorch。

检查当前环境：

```bash
python --version
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
nvidia-smi
```

`ReChorus/requirements.txt` 为上游原始环境记录，其中包括较旧的 Python、PyTorch 及 Conda 风格条目，不宜直接在本实验的 Python 3.12 环境中整体执行 `pip install -r`。优先沿用已能运行的 GPU 版 PyTorch 2.5.1，并补齐 NumPy、Pandas、SciPy、scikit-learn、tqdm、PyYAML 等依赖；其他依赖按实际导入需求安装。FuxiCTR 版本可通过 `python -m pip show fuxictr` 核对。

### 目录说明

以下为本代码包的实际目录。README 位于整个作业仓库根目录，原项目内部结构保持不变。

```text
<repository>/
├── README.md
├── ReChorus/                   # 课程主实验代码
│   ├── src/main.py
│   ├── data/
│   │   ├── MovieLens_1M/prepare_ml1m_ctr.py
│   │   └── MIND_Large/prepare_mind_small_ctr.py
│   └── ...
├── FuxiCTR/
│   ├── FinalMLP-main/          # FuxiCTR 原作者实现
│   ├── DeepFM_torch/           # FuxiCTR 基线
│   └── DCN_torch/              # FuxiCTR 基线
└── results/                    # 两份实验结果汇总 Word 文件
```

如果只提交 ReChorus 主仓库，可将本 README 放在该仓库根目录，并把下文 `cd ReChorus` 改为进入当前目录。补充实验代码可单独归档。不要将原始大型数据、模型权重、环境缓存或账号密钥误提交到公共仓库；保留必要的代码、配置、日志及数据获取说明，并遵守原项目许可证和数据许可。

## 4. 主实验：ReChorus

### 4.1 数据准备

数据来源：[MovieLens-1M](https://grouplens.org/datasets/movielens/1m/)；[MIND](https://msnews.github.io/)。

在 ReChorus 中保留实际运行的预处理脚本：

| 数据集 | 预处理脚本 | 处理流程 |
| --- | --- | --- |
| MovieLens-1M | `data/MovieLens_1M/prepare_ml1m_ctr.py` | 原始评分/用户/电影数据；5-core 过滤、二值标签、时间特征、时间划分与冷启动过滤 |
| MIND-Small | `data/MIND_Large/prepare_mind_small_ctr.py` | `behaviors.tsv`、`news.tsv`；展开曝光点击标签、新闻类别与子类别、时间特征及划分 |

解压原始数据到下列位置（数据不包含在本仓库中）：

```text
ReChorus/data/
├── MovieLens_1M/ml-1m/
│   ├── ratings.dat
│   ├── movies.dat
│   └── users.dat
└── MIND_Large/MIND_small/
    ├── train/
    │   ├── behaviors.tsv
    │   └── news.tsv
    └── dev/
        ├── behaviors.tsv
        └── news.tsv
```

从仓库根目录执行（会生成或覆盖预处理输出，若已有数据请先备份）：

```bash
python ReChorus/data/MovieLens_1M/prepare_ml1m_ctr.py
python ReChorus/data/MIND_Large/prepare_mind_small_ctr.py
```

脚本自行切换到其所在目录，输出分别为 `ReChorus/data/ML_1MCTR/` 与 `ReChorus/data/MINDSmallCTR/`。两者均包含 `train.csv`、`dev.csv`、`test.csv`、`item_meta.csv` 及 ID 映射文件。训练时的数据集 ID 分别为 `ML_1MCTR` 与 `MINDSmallCTR`。

三个模型共享相同的数据划分、特征配置及 `ContextReader_context101.pkl` 缓存。若修改数据或字段配置，应重新构建对应缓存，避免读取旧数据。

### 4.2 模型参数

| 数据集 | 模型 | LR | L2 | 隐藏层 | Dropout | 其他 |
| --- | --- | ---: | ---: | --- | --- | --- |
| ML-1M | FinalMLP | 0.005 | 1e-6 | [64] / [64,64] | 0.2 / 0.5 | BN 开启；门控 [256,64]；1 融合头 |
| ML-1M | DeepFM | 0.001 | 1e-4 | [512,128] | 0.2 | — |
| ML-1M | DCN | 0.0005 | 1e-4 | [512,128] | 0 | Cross=1；reg=0.5 |
| MIND-Small | FinalMLP | 0.005 | 0 | [64] / [256] | 0 / 0 | BN 关闭；门控 [64]；1 融合头 |
| MIND-Small | DeepFM | 0.0005 | 0 | [512,64] | 0.2 | — |
| MIND-Small | DCN | 0.0005 | 0 | [128,64] | 0.8 | Cross=4；reg=1.0 |

共同配置：Embedding 64、CTR 模式、BCE（DCN 另有交叉层正则项）、验证 AUC 最优权重用于最终测试。MIND-Small 沿用 MIND-Large 推荐超参数；原始日志已确认：ML-1M 的 DCN dropout=0，两个数据集的 FinalMLP 均使用 num_heads=1。

### 4.3 / 4.4 运行主实验（六组命令）

以下命令根据代码包内六份真实日志的 `Arguments` 表及预处理脚本整理，复用实际参数；不是逐字恢复历史命令。请从仓库根目录进入 `ReChorus/src`，在 Bash 中运行。新日志使用 `repro_` 前缀，避免覆盖已归档日志。框架自身的模型及内部预测目录仍可能覆盖同名历史运行，请在新的工作副本中复现。

```bash
cd ReChorus/src
set -o pipefail
COMMON=(--model_mode CTR --path ../data/ --gpu 0 --random_seed 2021
        --epoch 100 --early_stop 10 --num_neg 0 --batch_size 1024
        --metric AUC,Log_loss --include_item_features 1
        --include_situation_features 1 --loss_n BCE --emb_size 64)
TIME_CONTEXT=c_hour_c,c_weekday_c,c_period_c,c_day_f

# MovieLens-1M
python -u main.py "${COMMON[@]}" --model_name FinalMLP --dataset ML_1MCTR \
    --lr 0.005 --l2 1e-6 --mlp1_hidden_units '[64]' --mlp2_hidden_units '[64,64]' \
    --mlp1_dropout 0.2 --mlp2_dropout 0.5 --mlp1_batch_norm 1 --mlp2_batch_norm 1 \
    --use_fs 1 --num_heads 1 --fs_hidden_units '[256,64]' \
    --fs1_context "$TIME_CONTEXT" --fs2_context i_genre_c,i_title_c \
    2>&1 | tee ../repro_FinalMLP_ML1M.log
python -u main.py "${COMMON[@]}" --model_name DeepFM --dataset ML_1MCTR \
    --lr 0.001 --l2 1e-4 --layers '[512,128]' --dropout 0.2 \
    2>&1 | tee ../repro_DeepFM_ML1M.log
python -u main.py "${COMMON[@]}" --model_name DCN --dataset ML_1MCTR \
    --lr 0.0005 --l2 1e-4 --layers '[512,128]' --dropout 0 \
    --cross_layer_num 1 --reg_weight 0.5 2>&1 | tee ../repro_DCN_ML1M.log

# MIND-Small
python -u main.py "${COMMON[@]}" --model_name FinalMLP --dataset MINDSmallCTR \
    --lr 0.005 --l2 0 --mlp1_hidden_units '[64]' --mlp2_hidden_units '[256]' \
    --mlp1_dropout 0 --mlp2_dropout 0 --mlp1_batch_norm 0 --mlp2_batch_norm 0 \
    --use_fs 1 --num_heads 1 --fs_hidden_units '[64]' \
    --fs1_context "$TIME_CONTEXT" --fs2_context i_category_c,i_subcategory_c \
    2>&1 | tee ../repro_FinalMLP_MINDSmall.log
python -u main.py "${COMMON[@]}" --model_name DeepFM --dataset MINDSmallCTR \
    --lr 0.0005 --l2 0 --layers '[512,64]' --dropout 0.2 \
    2>&1 | tee ../repro_DeepFM_MINDSmall.log
python -u main.py "${COMMON[@]}" --model_name DCN --dataset MINDSmallCTR \
    --lr 0.0005 --l2 0 --layers '[128,64]' --dropout 0.8 \
    --cross_layer_num 4 --reg_weight 1.0 2>&1 | tee ../repro_DCN_MINDSmall.log
```

### 4.5 主实验结果

| 数据集 | 模型 | Val AUC ↑ | Val LogLoss ↓ | Test AUC ↑ | Test LogLoss ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| MovieLens-1M | FinalMLP | **0.7872** | 0.5778 | **0.7851** | 0.5812 |
| MovieLens-1M | DeepFM | 0.7831 | 0.6060 | 0.7733 | 0.6143 |
| MovieLens-1M | DCN | 0.7833 | **0.5662** | 0.7778 | **0.5553** |
| MIND-Small | FinalMLP | **0.6930** | 0.1641 | 0.6423 | 0.1315 |
| MIND-Small | DeepFM | 0.6925 | 0.1798 | **0.6443** | 0.1414 |
| MIND-Small | DCN | 0.6824 | **0.1628** | 0.6224 | **0.1301** |

FinalMLP 在 MovieLens-1M 上的测试 AUC 分别较 DeepFM、DCN 提高 1.18、0.73 个百分点；在 MIND-Small 上与 DeepFM 的测试 AUC 差距仅 0.20 个百分点，同时 LogLoss 低于 DeepFM。

## 5. 补充实验：FuxiCTR

### 5.1 数据及配置

采用原论文对应的 Frappe_x1 与 MovieLensLatest_x1 数据划分。各项目以 `run_expid.py` 为入口，通过 `config/` 下的 YAML 配置指定数据集、特征和模型参数。数据集路径应按部署机器修改；DeepFM 与 DCN 共用数据路径。FinalMLP 使用 FuxiCTR 2.0.1，两种基线使用 2.3.9。DCN 的兼容性处理包括为 `RankDataLoader` 调用补充 `make_iterator()`，不改变模型前向结构。

共同设置：Seed=2021，Batch=4096，Adam，LR=0.001，Epoch=100，Early stopping patience=2。具体 Embedding、隐藏层、门控与交叉层配置以实际执行的 YAML 为准。

### 5.2 运行方式

通过原论文资源 [FinalMLP](https://reczoo.github.io/FinalMLP) 获取对应预处理数据（Frappe_x1、MovieLensLatest_x1），分别按各项目 `dataset_config.yaml` 放置 `train.csv`、`valid.csv`、`test.csv`。FinalMLP-main 和 DeepFM_torch 的默认数据路径均位于各自的 `data/Frappe/Frappe_x1/` 和 `data/Movielens/MovielensLatest_x1/` 下；DCN 复用 DeepFM 的数据。

DCN 的原始 YAML 保留了 AutoDL 的绝对路径。换机器后，将 `FuxiCTR/DCN_torch/config/dataset_config.yaml` 中的 `/root/autodl-tmp/DeepFM_torch/data` 替换为 `../DeepFM_torch/data`（从 DCN_torch 目录运行时），或改成实际绝对路径。

分别在 FuxiCTR 2.0.1（FinalMLP）和 FuxiCTR 2.3.9（两个基线）环境中运行下列命令。各 expid 已在随附 YAML 与原始日志中核对。每个代码块均假定从本仓库根目录开始；建议在新的工作副本中运行，以免覆盖原日志或生成文件。

```bash
cd FuxiCTR/FinalMLP-main
python -u run_expid.py --config ./config/ --expid FinalMLP_frappe_x1_004_e1ab402f --gpu 0
python -u run_expid.py --config ./config/ --expid FinalMLP_movielenslatest_x1_004_498f3e4f --gpu 0
```

```bash
cd FuxiCTR/DeepFM_torch
python -u run_expid.py --config ./config/ --expid DeepFM_frappe_x1 --gpu 0
python -u run_expid.py --config ./config/ --expid DeepFM_movielenslatest_x1 --gpu 0
```

```bash
cd FuxiCTR/DCN_torch
python -u run_expid.py --config ./config/ --expid DCN_frappe_x1 --gpu 0
python -u run_expid.py --config ./config/ --expid DCN_movielenslatest_x1 --gpu 0
```

### 5.3 补充实验结果

| 数据集 | 模型 | Val AUC ↑ | Val LogLoss ↓ | Test AUC ↑ | Test LogLoss ↓ | 原论文 AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Frappe | FinalMLP | **0.985386** | **0.144608** | **0.984612** | **0.149762** | 0.9861 |
| Frappe | DeepFM | 0.974384 | 0.231738 | 0.973142 | 0.237829 | 0.9842 |
| Frappe | DCN | 0.974104 | 0.255773 | 0.972371 | 0.265972 | 0.9839 |
| MovieLens Latest | FinalMLP | **0.971341** | **0.211621** | **0.971265** | **0.211790** | 0.9720 |
| MovieLens Latest | DeepFM | 0.949861 | 0.276534 | 0.949644 | 0.276874 | 0.9685 |
| MovieLens Latest | DCN | 0.949884 | 0.270249 | 0.950477 | 0.268291 | 0.9687 |

FinalMLP 在两个数据集的 AUC 和 LogLoss 上均领先基线，与原论文的性能趋势一致。其 Test AUC 与原论文仅相差 0.1488、0.0735 个百分点，较好地复现了原论文的主要结果。原论文采用多种子统计，本次为固定种子的单次运行；基线调参预算及框架版本也不同。

## 6. 训练效率

| 框架 | 数据集 | 模型 | 实际训练轮数 | 训练耗时 (s) |
| --- | --- | --- | ---: | ---: |
| ReChorus | ML-1M | FinalMLP | 22 | 269.2 |
| ReChorus | ML-1M | DeepFM | 16 | 164.1 |
| ReChorus | ML-1M | DCN | 15 | 146.8 |
| ReChorus | MIND-Small | FinalMLP | 12 | 496.3 |
| ReChorus | MIND-Small | DeepFM | 14 | 531.7 |
| ReChorus | MIND-Small | DCN | 11 | 462.7 |
| FuxiCTR | Frappe | FinalMLP | 16 | 19.163 |
| FuxiCTR | Frappe | DeepFM | 17 | 15.711 |
| FuxiCTR | Frappe | DCN | 20 | 17.353 |
| FuxiCTR | MovieLens Latest | FinalMLP | 15 | 73.759 |
| FuxiCTR | MovieLens Latest | DeepFM | 5 | 17.647 |
| FuxiCTR | MovieLens Latest | DCN | 5 | 17.381 |

训练轮数包含触发早停的最后一轮。FinalMLP 在部分数据集上的单轮计算开销较大；MIND-Small 上第 3 轮达到最佳验证 AUC，随后出现过拟合迹象。总耗时还受到数据规模、早停轮数和模型配置影响，不直接等同于模型本身的计算复杂度。

## 7. 日志与复现核验

ReChorus 的主要日志文件位于项目根目录（使用前述 `tee` 命令时），最佳模型保存在 `model/`，框架日志和预测结果位于 `log/`。最终结果以重新加载最佳模型后的 `Dev After Training` 与 `Test After Training` 为准，而非最后一个 Epoch 的指标。

```bash
# 在 ReChorus 根目录执行
for f in FinalMLP_ML1M.log DeepFM_ML1M.log DCN_ML1M.log \
         FinalMLP_MINDSmall.log DeepFM_MINDSmall.log DCN_MINDSmall.log; do
    if [ -f "$f" ]; then
        echo "===== $f ====="
        grep -E 'Dev +After Training|Test +After Training' "$f" | tail -n 2
    fi
done
```

FuxiCTR 本次六组运行的原始日志位于三个模型目录下的 `checkpoints/` 子目录中，日期为 2026-12-03 至 2026-12-09；`FinalMLP-main/results/` 内的 2022 年日志是上游作者提供的历史记录，并非本次运行。请勿将二者混淆。`results/` 中另附两份课程实验汇总。以上表格已与本次12组真实日志的最终验证和测试指标核对，命令仅做静态整理，未重新训练验证。

## 8. 结论

FinalMLP 在四个数据集中的三个取得最高测试 AUC，并在两个原论文对应数据集上同时获得最优 AUC 和 LogLoss。结果说明，经过合理设计的双流 MLP、流特定特征选择与双线性交互融合能够组成具有竞争力的 CTR 预测模型，在多个数据场景下与 FM、Cross Network 等显式交互模型相比具有良好表现。

在新闻推荐场景中，FinalMLP 的 AUC 略低于 DeepFM，但概率预测误差更低；训练效率和过拟合控制仍有进一步优化空间。本项目为单随机种子复现，不将整体模型性能差异解释为某个模块的独立贡献。

## 9. 原论文与开源项目

- Mao K., Zhu J., Su L., et al. *FinalMLP: An Enhanced Two-Stream MLP Model for CTR Prediction*. AAAI 2023.
- Guo H., Tang R., Ye Y., et al. *DeepFM: A Factorization-Machine Based Neural Network for CTR Prediction*. IJCAI 2017.
- Wang R., Fu B., Fu G., Wang M. *Deep & Cross Network for Ad Click Predictions*. ADKDD 2017.
- [ReChorus](https://github.com/THUwangcy/ReChorus) — 课程指定框架。
- [FuxiCTR](https://github.com/reczoo/FuxiCTR) — CTR 模型库及实验框架。
- [FinalMLP 官方项目](https://reczoo.github.io/FinalMLP) — 论文与数据资源。
- [RecZoo](https://github.com/reczoo) — 公开推荐系统实现与基准资源。

本项目使用上述公开研究成果与框架进行课程复现，原始代码及数据遵循各自的许可证和使用条款。
