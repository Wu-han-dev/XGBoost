# Multi-Scale XGBoost-SHAP Carbon-Storage Driver Screening

一个自动化的多尺度 XGBoost + SHAP 碳储量驱动因子筛选工具。

## 目录

- [项目简介](#项目简介)
- [功能特性](#功能特性)
- [工作流程](#工作流程)
- [环境配置](#环境配置)
- [安装步骤](#安装步骤)
- [使用方法](#使用方法)
- [输入数据](#输入数据)
- [输出结果](#输出结果)
- [结果解读示例](#结果解读示例)
- [项目结构](#项目结构)
- [常见问题](#常见问题)
- [贡献指南](#贡献指南)
- [版本更新](#版本更新)
- [许可证](#许可证)
- [引用方式](#引用方式)
- [联系方式](#联系方式)
- [致谢](#致谢)

## 项目简介

本项目用于在多个空间尺度下自动训练 XGBoost 回归模型，结合 Optuna 超参数优化与 SHAP 可解释性分析，筛选影响碳储量的关键驱动因子。

主要工作流程：

1. 扫描指定根目录下的多个尺度子文件夹（A2000Z、A2500Z …… A5000Z）。
2. 对每个尺度的 CSV 数据使用相同的训练/测试划分与超参数搜索设置训练 XGBoost。
3. 按测试集 RMSE 排序，选出最优尺度。
4. 在最优尺度上运行 SHAP 分析，导出可复用的表格与图形。

## 功能特性

- **多尺度自动扫描与对比**
- **Optuna 自动超参数优化**
- **一致的训练/测试划分**，保证跨尺度公平比较
- **SHAP 全局与局部特征贡献分析**
- **表格与图片结果自动导出**

## 工作流程

下图展示了从数据准备到结果输出的完整流程：

```
            ┌────────────────────────────┐
            │  准备多尺度 CSV 数据       │
            │  (A2000Z ~ A5000Z)         │
            └─────────────┬──────────────┘
                          │
                          ▼
            ┌────────────────────────────┐
            │  脚本扫描并加载各尺度数据  │
            └─────────────┬──────────────┘
                          │
                          ▼
            ┌────────────────────────────┐
            │  统一划分训练集 / 测试集   │
            └─────────────┬──────────────┘
                          │
                          ▼
            ┌────────────────────────────┐
            │  Optuna 搜索 XGBoost       │
            │  最优超参数                 │
            └─────────────┬──────────────┘
                          │
                          ▼
            ┌────────────────────────────┐
            │  评估测试 RMSE，排序尺度   │
            └─────────────┬──────────────┘
                          │
                          ▼
            ┌────────────────────────────┐
            │  在最优尺度运行 SHAP 分析  │
            └─────────────┬──────────────┘
                          │
                          ▼
            ┌────────────────────────────┐
            │  导出表格与可视化结果      │
            └────────────────────────────┘
```

## 环境配置

### Python 版本

- **python**: 3.9

### 核心依赖

| Package             | Version   |
| ------------------- | --------- |
| alembic             | 1.16.5    |
| bzip2               | 1.0.8     |
| ca-certificates     | 2026.5.14 |
| cloudpickle         | 3.1.2     |
| colorama            | 0.4.6     |
| colorlog            | 6.10.1    |
| contourpy           | 1.0.7     |
| cycler              | 0.12.1    |
| et-xmlfile          | 2.0.0     |
| expat               | 2.8.2     |
| fonttools           | 4.60.2    |
| greenlet            | 3.2.4     |
| imageio             | 2.37.2    |
| importlib-resources | 6.5.2     |
| joblib              | 1.5.3     |
| kiwisolver          | 1.4.7     |
| lazy-loader         | 0.5       |
| libexpat            | 2.8.2     |
| libffi              | 3.4.8     |
| libzlib             | 1.3.2     |
| lime                | 0.2.0.1   |
| llvmlite            | 0.43.0    |
| lxml                | 6.1.1     |

### 业务依赖（脚本运行必需）

以下包由 `scale_xgb_shap_auto.py` 在启动时校验，缺失将报错退出：

- pandas
- numpy
- scikit-learn
- xgboost
- shap
- optuna
- matplotlib
- openpyxl
- joblib

## 安装步骤

### 1. 准备 Python 3.9 环境

推荐使用 conda 或 pyenv 创建独立环境：

```bash
conda create -n xgb-shap python=3.9 -y
conda activate xgb-shap
```

### 2. 安装基础包（按环境配置表中的版本）

```bash
pip install alembic==1.16.5 \
            bzip2==1.0.8 \
            ca-certificates==2026.5.14 \
            cloudpickle==3.1.2 \
            colorama==0.4.6 \
            colorlog==6.10.1 \
            contourpy==1.0.7 \
            cycler==0.12.1 \
            et-xmlfile==2.0.0 \
            expat==2.8.2 \
            fonttools==4.60.2 \
            greenlet==3.2.4 \
            imageio==2.37.2 \
            importlib-resources==6.5.2 \
            joblib==1.5.3 \
            kiwisolver==1.4.7 \
            lazy-loader==0.5 \
            libexpat==2.8.2 \
            libffi==3.4.8 \
            libzlib==1.3.2 \
            lime==0.2.0.1 \
            llvmlite==0.43.0 \
            lxml==6.1.1
```

### 3. 安装业务依赖包

```bash
pip install pandas numpy scikit-learn xgboost shap optuna matplotlib openpyxl joblib
```

### 4. 验证环境

```bash
python scale_xgb_shap_auto.py --help
```

若能正常输出帮助信息，说明环境配置成功。

## 使用方法

### 命令行运行

```bash
python scale_xgb_shap_auto.py --base "YOUR PATH"
```

将 `YOUR PATH` 替换为你的数据根目录绝对路径。

### 参数说明

| 参数     | 说明                                                                                     |
| -------- | ---------------------------------------------------------------------------------------- |
| `--base` | 包含 A2000Z、A2500Z、A3000Z、A3500Z、A4000Z、A4500Z、A5000Z 子文件夹的根目录路径（必填） |

## 输入数据

在 `--base` 指定的根目录下，按以下结构组织数据：

```
YOUR PATH/
├── A2000Z/
│   └── data.csv
├── A2500Z/
│   └── data.csv
├── A3000Z/
│   └── data.csv
├── A3500Z/
│   └── data.csv
├── A4000Z/
│   └── data.csv
├── A4500Z/
│   └── data.csv
└── A5000Z/
    └── data.csv
```

- 每个尺度文件夹内需要包含可读取的 CSV 文件。
- 所有尺度的 CSV 应使用相同的数据列结构（特征列 + 目标列）。
- 脚本会自动跳过不存在的尺度文件夹。

## 输出结果

脚本运行完成后，会在输出目录中生成：

- **多尺度对比表**：各尺度的测试 RMSE 等指标
- **最优尺度标识**：按 RMSE 排序的最佳尺度
- **SHAP 分析结果**：最优尺度下的特征贡献表格与可视化图形
- **可复用中间文件**：训练好的模型、特征重要性等

## 结果解读示例

下面是一个典型的多尺度 RMSE 对比表示例（数值仅作演示）：

| 尺度   | 测试 RMSE | 测试 R²  | 备注        |
| ------ | --------- | -------- | ----------- |
| A2000Z | 12.35     | 0.78     | —           |
| A2500Z | 10.87     | 0.82     | —           |
| A3000Z | 9.21      | 0.86     | —           |
| A3500Z | 8.74      | 0.88     | —           |
| A4000Z | **8.12**  | **0.90** | 🌟 最优尺度 |
| A4500Z | 8.65      | 0.87     | —           |
| A5000Z | 9.03      | 0.85     | —           |

解读建议：

- **RMSE 越小、R² 越接近 1** 表示模型拟合越好。
- 当 RMSE 随尺度变化呈"先降后升"的 U 型曲线时，拐点附近的尺度往往最具生态学意义。
- 结合 SHAP 的 `summary_plot` 和 `dependence_plot` 可进一步分析每个驱动因子的方向性与交互效应。

## 项目结构

```
Github_xgboost/
├── scale_xgb_shap_auto.py   # 主脚本：多尺度 XGBoost + SHAP 自动分析
└── README.md                # 项目说明文档
```

## 常见问题

### Q1: 启动时提示缺少依赖？

根据错误信息中列出的包名，使用 `pip install <package>` 安装即可。

### Q2: SHAP 计算很慢怎么办？

可以先减少 Optuna 试验次数，或在小数据子集上验证流程，再进行全量运行。

### Q3: 如何修改搜索的尺度范围？

编辑 `scale_xgb_shap_auto.py` 中扫描的尺度列表（A2000Z ~ A5000Z）即可。

### Q4: Windows 下路径如何书写？

直接使用双反斜杠或正斜杠，例如：

```bash
python scale_xgb_shap_auto.py --base "E:\data\scales"
# 或
python scale_xgb_shap_auto.py --base "E:/data/scales"
```

## 贡献指南

欢迎任何形式的贡献！在提交 Pull Request 之前，请确保：

1. Fork 本仓库并新建特性分支：`git checkout -b feature/your-feature`
2. 保持代码风格一致（PEP 8），必要时附上注释与单元测试。
3. 在 PR 描述中清晰说明改动动机与测试方式。
4. 对应的 README 或示例同步更新。

Bug 反馈与功能建议可通过 [Issues](#联系方式) 提交。

## 版本更新

| 版本   | 日期       | 主要变更                                          |
| ------ | ---------- | ------------------------------------------------- |
| v1.0.0 | 2026-07-10 | 首次发布：多尺度 XGBoost + Optuna + SHAP 自动分析 |

## 许可证

本项目使用 MIT 许可证开源，详情请参阅 `LICENSE` 文件。

```
MIT License

Copyright (c) 2026 Github_xgboost Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```

## 引用方式

如果您在学术研究中使用本项目，请按以下格式引用：

```bibtex
@software{github_xgboost_2026,
  title  = {Multi-Scale XGBoost-SHAP Carbon-Storage Driver Screening},
  author = {Github\_xgboost Contributors},
  year   = {2026},
  url    = {https://github.com/your-repo/Github_xgboost}
}
```

## 致谢

本项目的完成离不开以下开源社区与开发者的支持，特此致以诚挚的谢意：

### 开源框架

- **[XGBoost](https://github.com/dmlc/xgboost)** — 高效、可扩展的梯度提升库，为本项目提供核心回归与超参数搜索能力。
- **[SHAP](https://github.com/shap/shap)** — 基于博弈论的可解释性框架，使模型预测的归因分析成为可能。
- **[Optuna](https://github.com/optuna/optuna)** — 灵活的超参数优化框架，显著提升了模型调参效率。
- **[scikit-learn](https://github.com/scikit-learn/scikit-learn)** — 经典机器学习工具集，提供了数据划分与评估指标。
- **[pandas](https://github.com/pandas-dev/pandas)** & **[NumPy](https://github.com/numpy/numpy)** — 数据处理与科学计算的基础。
- **[Matplotlib](https://github.com/matplotlib/matplotlib)** — 科研论文级别的可视化支持。
- **[openpyxl](https://foss.heptapod.net/openpyxl/openpyxl)** — Excel 文件读写支持。
- **[joblib](https://github.com/joblib/joblib)** — 轻量级并行计算与模型持久化。

### 间接依赖

感谢 `alembic`、`bzip2`、`ca-certificates`、`cloudpickle`、`colorama`、`colorlog`、`contourpy`、`cycler`、`et-xmlfile`、`expat`、`fonttools`、`greenlet`、`imageio`、`importlib-resources`、`kiwisolver`、`lazy-loader`、`libexpat`、`libffi`、`libzlib`、`lime`、`llvmlite`、`lxml` 等基础依赖库的作者与维护者，正是这些优秀组件让本项目得以稳定运行。

### 数据与方法

- 感谢合作单位提供多尺度碳储量与驱动因子数据。
- 感谢所有在 SHAP、Optuna、XGBoost 文档、博客与社区中分享经验的研究者与开发者。

### 个人

- 感谢项目维护者与所有提交 Issue、PR、讨论的贡献者。
- 感谢家人与同事在项目研发过程中给予的支持与鼓励。

> 如果本项目对您的研究或工作有帮助，欢迎 Star、Fork 与引用！
