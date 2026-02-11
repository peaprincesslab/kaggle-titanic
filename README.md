# Kaggle Titanic 竞赛项目

基于 [Kaggle - Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) 的入门练习项目，使用多种建模方案预测乘客是否生还。

## 环境

- Python 3.8+
- 依赖见 `requirements.txt`

```bash
pip install -r requirements.txt
```

## 数据

将竞赛提供的 `train.csv`、`test.csv`、`gender_submission.csv` 放入项目下的 `titanic/` 目录。

## 快速运行

| 脚本 | 说明 |
|------|------|
| `python src/train_lightgbm.py` | LightGBM 单模型基线 |
| `python src/train_stacking.py` | Stacking 多模型融合 |
| `python src/train_optimized.py` | 目标编码 + 三模型融合（控制过拟合） |
| `python src/train_v080.py` | 冲击 0.80 的整合方案 |
| `python src/train_stacking_optuna.py` | Stacking + Optuna 超参搜索 |

提交文件会生成在 `submissions/`，交叉验证报告在 `reports/`。

## 项目结构

```
kaggle-titanic/
├── titanic/          # 原始数据
├── src/              # 训练脚本
├── submissions/      # 生成的提交 CSV
├── reports/          # CV 结果等报告
├── doc/              # 各方案技术说明
├── 题目说明.md       # 竞赛题目说明
├── 详细设计.md       # 项目详细设计
└── requirements.txt
```

## 文档

- `题目说明.md`：竞赛规则与数据说明  
- `详细设计.md`：数据、特征、建模与提交流程设计  
- `doc/*.md`：各脚本对应的技术说明（策略、参数、优缺点）
