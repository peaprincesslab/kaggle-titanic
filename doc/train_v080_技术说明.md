# train_v080 技术说明

对应脚本：`src/train_v080.py`

## 1. 方案定位

面向 Kaggle Public Score **0.80** 的整合方案，综合 Stacking（丰富特征、多模型融合）与 Optimized（目标编码、防泄漏）的优点，去除易过拟合的高基数特征。

---

## 2. 策略选择与技术说明

### 2.1 特征集合（相对 Stacking 的取舍）

| 保留特征 | 作用 |
|----------|------|
| Pclass, Sex, Age, SibSp, Parch, Fare, Embarked | 原始强信号 |
| Title, FamilySize, IsAlone, FamilyCategory | 家庭与称谓相关 |
| TicketGroupSize, IsSharedTicket | 票务同行关系（低基数） |
| CabinDeck, FareLog, FarePerPerson | 舱位与票价衍生 |
| AgeBucket, IsChild | 年龄离散与儿童标记 |

| 移除特征 | 原因 |
|----------|------|
| FamilyId | 高基数，易泄漏，测试集分布不同时泛化差 |
| TicketPrefix | 高基数，易过拟合 |

### 2.2 目标编码（CV 内拟合）

对 **Sex, Title, Pclass, CabinDeck, Embarked, AgeBucket, FamilyCategory** 做目标编码，平滑参数 `TE_SMOOTHING=10`。每折仅用训练子集拟合，避免泄漏。

### 2.3 四模型融合

LightGBM + XGBoost + CatBoost + GradientBoosting，对预测概率取平均后以 0.5 为阈值二值化。正则化介于 Stacking 与 Optimized 之间，兼顾表达力与泛化。

### 2.4 输出

- `submission_v080_*.csv`：全量训练四模型融合
- `submission_v080_blend_*.csv`：5 折 Blending 预测平均

---

## 3. 预期效果

- **CV 准确率**：约 0.83–0.86
- **Kaggle Public**：目标 0.78–0.80
- **适用场景**：冲击 0.80，在特征丰富度与泛化之间取得平衡
