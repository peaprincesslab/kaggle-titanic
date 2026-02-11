# train_stacking 技术说明

对应脚本：`src/train_stacking.py`

## 1. 方案定位

在 LightGBM 基础上引入**多模型堆叠 (Stacking)** 和**更丰富的特征工程**，追求更高 CV 分数和更鲁棒的预测。

---

## 2. 策略选择与技术说明

### 2.1 为何选择 Stacking

| 选择理由 | 说明 |
|----------|------|
| 模型多样性 | 逻辑回归、随机森林、GBDT、LightGBM 等不同归纳偏置，可互补 |
| 降低方差 | 通过元学习器融合，单模型错误可被其他模型纠正 |
| 利用强基学习器 | 树模型在 Titanic 上表现较好，Stacking 可进一步发挥其优势 |
| 与 sklearn 集成 | 使用 `StackingClassifier`，实现简单、易复现 |

### 2.2 特征工程策略（相对 LightGBM 的扩展）

| 策略 | 作用 | 优缺点 |
|------|------|--------|
| **票号分组 (TicketGroupSize, IsSharedTicket)** | 统计同票人数，体现同行关系 | 优点：与家庭结构相关；缺点：部分 Ticket 噪声大 |
| **人均票价 (FarePerPerson)** | Fare / FamilySize，更贴近个人消费能力 | 优点：削弱家庭规模对票价的影响；缺点：FamilySize=0 时需特殊处理 |
| **儿童标签 (IsChild)** | Age < 14 的二值特征 | 优点：直接刻画“妇女儿童优先”；缺点：与 AgeBucket 部分重叠 |
| **家庭 ID (FamilyId)** | 姓氏 + 家庭规模，稀有家庭归为 SmallFamily | 优点：可捕捉家庭共生死模式；缺点：高基数、易泄漏 |
| **StandardScaler** | 对数值特征标准化 | 优点：便于逻辑回归收敛；缺点：树模型本身对尺度不敏感 |

### 2.3 基学习器与元学习器

| 模型 | 角色 | 作用 |
|------|------|------|
| LogisticRegression | 基学习器 | 提供线性决策边界，与树模型形成互补 |
| RandomForest | 基学习器 | 集成多棵弱树，降低方差 |
| GradientBoosting | 基学习器 | 串行 boosting，拟合残差 |
| LightGBM | 基学习器 | 高效梯度提升，表达力强 |
| LogisticRegression | 元学习器 | 在基学习器输出上做线性组合，输出最终预测 |

### 2.4 预处理与验证

| 技术 | 作用 | 优缺点 |
|------|------|--------|
| **StackingClassifier (cv=5)** | 内部 5 折生成 OOF 预测，避免元学习器过拟合 | 优点：自动防泄漏；缺点：训练时间约为单模型 5 倍以上 |
| **FunctionTransformer (to_dense)** | 将 OneHotEncoder 稀疏输出转为稠密 | 优点：兼容 StackingClassifier；缺点：增加内存占用 |

---

## 3. 预期效果

- **CV 准确率**：通常高于单 LightGBM，约 0.82–0.85
- **Kaggle 榜单**：若存在过拟合，CV 与榜单仍可能有 5–8 个百分点差距
- **适用场景**：在 baseline 基础上追求更高 CV 分数，并尝试模型融合

---

## 4. 优缺点总结

| 优点 | 缺点 |
|------|------|
| 多模型融合，提高鲁棒性 | 训练和推理时间明显增加 |
| 特征更丰富，信息量更大 | 高基数特征（FamilyId、TicketPrefix）易过拟合 |
| 使用 Stacking，结构清晰 | 未在 CV 内做目标编码，存在潜在泄漏风险 |
| 数值特征标准化，有利于 LR | 正则仍偏弱，泛化提升有限 |
