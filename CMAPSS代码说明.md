# C-MAPSS 剩余寿命分析代码说明

本目录中的 [cmapps_rul_analysis.py](C:/Users/116116/Desktop/codex_data/cmapps_rul_analysis.py) 用于复现论文中的核心数据分析流程。

## 1. 需要准备的数据文件

请将 `C-MAPSS` 数据集中的以下文件放入同一个目录，例如 `C:\Users\116116\Desktop\codex_data\CMAPSSData`：

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

## 2. 运行命令

在 PowerShell 中执行：

```powershell
& 'C:\Users\116116\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' `
  'C:\Users\116116\Desktop\codex_data\cmapps_rul_analysis.py' `
  --data-dir 'C:\Users\116116\Desktop\codex_data\CMAPSSData' `
  --subset FD001 `
  --output-dir 'C:\Users\116116\Desktop\codex_data\analysis_outputs'
```

## 3. 脚本完成的工作

- 读取 `FD001` 训练集、测试集和真实 `RUL`
- 构造截断后的 `RUL` 标签，默认上限为 `125`
- 对工况参数和传感器变量做方差筛选
- 对保留特征做标准化
- 采用滑动窗口构造时间序列样本
- 训练 `RidgeLinear` 基线模型
- 如果本地安装了 `scikit-learn`，自动增加 `RandomForest` 和 `BoostedTrees/XGBoost`
- 如果本地安装了 `PyTorch`，自动训练 `LSTM`
- 输出数据摘要、特征统计和模型结果

## 4. 输出文件说明

脚本运行后会在 `output-dir` 下生成：

- `dataset_summary.json`：数据集概要统计
- `feature_statistics.csv`：特征描述统计和方差
- `standardization_parameters.csv`：标准化参数
- `model_results.csv`：模型评价结果
- `predictions_*.csv`：各模型预测值与真实值

## 5. 当前环境限制

我在当前机器上检测到：

- 已有：`numpy`、`pandas`
- 暂无：`scikit-learn`、`PyTorch`、`matplotlib`
- 当前工作区也还没有 `train_FD001.txt` 等原始数据文件

因此，这份代码已经可以直接运行，但要完整复现论文里的随机森林、提升树和 `LSTM`，还需要：

1. 下载并放入 `C-MAPSS` 数据文件
2. 安装 `scikit-learn`
3. 如需 `LSTM`，安装 `PyTorch`

