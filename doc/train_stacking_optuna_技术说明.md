# train_stacking_optuna 技术说明

对应脚本：`src/train_stacking_optuna.py`

## 1. 方案定位

在 **Stacking 方案**（`train_stacking.py`）基础上，使用 **Optuna** 对基学习器与元学习器的关键超参做贝叶斯优化，自动搜索更优配置，生成提交文件与最佳参数报告。目标是在不改变特征与模型结构的前提下，通过调参提升 CV 准确率与榜单表现。

---

## 2. 策略选择与技术说明

### 2.1 为何使用 Optuna

| 选择理由 | 说明 |
|----------|------|
| 自动调参 | 替代人工网格/随机尝试，在给定试验次数内寻找更优组合 |
| TPE 采样 | Tree-structured Parzen Estimator 利用历史试验结果，比随机搜索更高效 |
| 与 sklearn 兼容 | 目标函数内构建 Pipeline、做 CV 评估即可，无需改训练流程 |
| 可复现 | 固定随机种子与试验次数，便于复现最佳参数 |

### 2.2 特征与模型结构

- **特征工程**：与 `train_stacking.py` 完全一致（称谓、家庭、票务、舱位、年龄分箱、FamilyId、TicketPrefix 等）。
- **模型结构**：LR + RandomForest + GradientBoosting + LightGBM 四基学习器，元学习器为 LogisticRegression；内部 5 折生成 OOF 预测。

### 2.3 搜索空间

| 模型 | 参数 | 搜索范围 |
|------|------|----------|
| LightGBM | num_leaves | 15–45 |
| LightGBM | reg_alpha | 0.05–0.8 |
| LightGBM | reg_lambda | 0.05–0.8 |
| LightGBM | n_estimators | 300–700 |
| LightGBM | learning_rate | 0.02–0.08 |
| RandomForest | max_depth | 4–8 |
| GradientBoosting | max_depth | 3–6 |
| GradientBoosting | n_estimators | 200–450 |
| 元学习器 LR | C | 0.2–1.2 |

基学习器 LR 的 `C` 固定为 0.5，未参与搜索。

### 2.4 流程概述

1. 加载数据，执行与 Stacking 相同的特征工程。
2. **Optuna 优化**：以 5 折分层交叉验证的**准确率**为目标，TPE 采样进行 `N_TRIALS` 次试验（默认 40，可在脚本中修改）。
3. 取**最佳参数**，用全量训练数据重新训练 Stacking 管线。
4. 对测试集预测，保存 `submission_stacking_optuna_*.csv`。
5. 将最佳 CV 准确率、最佳参数、提交路径写入 `reports/stacking_optuna_results.json`。

---

## 3. 预期效果

- **CV 准确率**：在相同特征与结构下，通常优于固定参数的 Stacking，具体取决于试验次数与搜索空间。
- **Kaggle 榜单**：若 CV 与榜单相关性较好，调参后有机会接近或略超原 Stacking 提交分数。
- **适用场景**：在认可 Stacking 特征与结构的前提下，希望自动化调参、减少人工试错时使用。

---

## 4. 优缺点总结

| 优点 | 缺点 |
|------|------|
| 自动搜索，节省人工调参 | 单次运行耗时随 N_TRIALS 增加（每试验含 5 折 CV） |
| 搜索空间可扩展（如增加更多参数） | 依赖 optuna，需单独安装 |
| 输出最佳参数与 CV 分数，便于追溯 | 最佳参数依赖随机种子与试验数，多次运行可能略有差异 |
| 与现有 Stacking 流程兼容，易对比 | 不改变特征或模型种类，提升上限受限于调参 |

---

## 5. 运行与依赖

- **运行**：`python src/train_stacking_optuna.py`
- **依赖**：`pip install optuna`（另需 lightgbm、scikit-learn、pandas 等，见 `requirements.txt`）
- **调参**：脚本内 `N_TRIALS = 40` 可改为更大值以增加搜索量。
