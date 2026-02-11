"""
使用 LightGBM 训练 Kaggle Titanic 竞赛模型的脚本。

流程概述（对应 `详细设计.md`）：
1. 读取训练/测试数据；
2. 执行特征工程与缺失值填补；
3. 构建包含预处理与 LightGBM 分类器的 sklearn Pipeline；
4. 通过分层交叉验证估计模型准确率；
5. 使用全量训练数据拟合最终模型；
6. 生成可直接提交到 Kaggle 的预测 CSV 文件。

运行方式：
    python src/train_lightgbm.py
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover - explicit error message for missing dependency
    raise ImportError(
        "LightGBM 未安装。请运行 `pip install lightgbm` 后再执行本脚本。"
    ) from exc


RANDOM_STATE: int = 42
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "titanic"
OUTPUT_DIR: Path = PROJECT_ROOT / "submissions"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"


TITLE_REPLACEMENTS: Dict[str, str] = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Countess": "Royalty",
    "Lady": "Royalty",
    "Sir": "Royalty",
    "Jonkheer": "Royalty",
    "Don": "Royalty",
    "Dona": "Royalty",
    "Capt": "Officer",
    "Col": "Officer",
    "Major": "Officer",
    "Dr": "Officer",
    "Rev": "Clergy",
    "the Countess": "Royalty",
}

COMMON_TITLES: Tuple[str, ...] = ("Mr", "Mrs", "Miss", "Master", "Officer", "Royalty", "Clergy")


@dataclass
class DatasetBundle:
    train: pd.DataFrame
    test: pd.DataFrame
    y: pd.Series
    feature_columns: List[str]


def load_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """读取原始训练/测试 CSV 数据。"""
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("缺少 Titanic 原始数据，请确认 `titanic` 目录包含 train.csv 与 test.csv。")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def extract_title(name: str) -> str:
    """从姓名中提取称谓（Title），用于后续年龄填补与特征工程。"""
    match = re.search(r",\s*([^\.]+)\.", name)
    return match.group(1).strip() if match else "Unknown"


def engineer_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> DatasetBundle:
    """执行特征工程与缺失值处理，返回封装后的数据集。"""
    train = train_df.copy()
    test = test_df.copy()

    # 将标签取出，便于仅对特征做变换
    y = train.pop("Survived")

    # 合并训练/测试，统一做特征工程，避免重复逻辑
    combined = pd.concat([train, test], axis=0, ignore_index=True)

    # 提取称谓并统一映射，降低稀有类别噪声
    combined["Title"] = combined["Name"].map(extract_title).replace(TITLE_REPLACEMENTS)
    combined.loc[~combined["Title"].isin(COMMON_TITLES), "Title"] = "Rare"

    # 构造家庭相关特征，刻画同行人数与是否独自出行
    combined["FamilySize"] = combined["SibSp"] + combined["Parch"] + 1
    combined["IsAlone"] = (combined["FamilySize"] == 1).astype(int)
    combined["FamilyCategory"] = pd.cut(
        combined["FamilySize"],
        bins=[0, 1, 4, 11],
        labels=["Solo", "Small", "Large"],
        include_lowest=True,
        right=True,
    )

    # 船票特征：提取字母前缀，识别票号类别
    combined["TicketPrefix"] = (
        combined["Ticket"]
        .astype(str)
        .str.replace(r"[^A-Za-z]", "", regex=True)
        .str.upper()
        .replace("", "NOPREFIX")
    )

    # 舱位特征：仅保留首字母（甲板），缺失统一标记
    combined["CabinDeck"] = combined["Cabin"].astype(str).str[0]
    combined.loc[combined["CabinDeck"].isin(["n", "N", ""]), "CabinDeck"] = "Unknown"
    combined.loc[combined["CabinDeck"] == "T", "CabinDeck"] = "Unknown"

    # 登船港口缺失以训练集众数填补
    embarked_mode = train_df["Embarked"].mode(dropna=True).iloc[0]
    combined["Embarked"] = combined["Embarked"].fillna(embarked_mode)

    # 票价缺失：按舱位+登船港口的中位数填补，兜底使用全局中位数
    fare_group_median = (
        train_df.groupby(["Pclass", "Embarked"], dropna=False)["Fare"]
        .median()
        .to_dict()
    )
    global_fare_median = train_df["Fare"].median()
    missing_fare_mask = combined["Fare"].isna()
    if missing_fare_mask.any():
        combined.loc[missing_fare_mask, "Fare"] = combined[missing_fare_mask].apply(
            lambda row: fare_group_median.get((row["Pclass"], row["Embarked"]), global_fare_median),
            axis=1,
        )

    combined["FareLog"] = np.log1p(combined["Fare"])

    # 年龄缺失：按称谓中位数填补，兜底使用全局中位数
    title_age_median = (
        train.assign(Title=train["Name"].map(extract_title).replace(TITLE_REPLACEMENTS))
        .assign(Title=lambda df_: df_["Title"].where(df_["Title"].isin(COMMON_TITLES), "Rare"))
        .groupby("Title")["Age"]
        .median()
        .to_dict()
    )
    global_age_median = train_df["Age"].median()
    combined["Age"] = combined.apply(
        lambda row: row["Age"]
        if not pd.isna(row["Age"])
        else title_age_median.get(row["Title"], global_age_median),
        axis=1,
    )
    combined["AgeBucket"] = pd.cut(
        combined["Age"],
        bins=[0, 12, 18, 35, 60, 120],
        labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"],
        include_lowest=True,
        right=False,
    )

    # 删除不再使用的原始列，减少噪声
    combined = combined.drop(columns=["Cabin", "Ticket"])

    feature_columns = [
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked",
        "Title",
        "FamilySize",
        "IsAlone",
        "FamilyCategory",
        "TicketPrefix",
        "CabinDeck",
        "FareLog",
        "AgeBucket",
    ]

    engineered_train = combined.iloc[: len(train)].copy()
    engineered_train["Survived"] = y.values
    engineered_test = combined.iloc[len(train) :].copy()

    return DatasetBundle(
        train=engineered_train,
        test=engineered_test,
        y=y,
        feature_columns=feature_columns,
    )


def build_pipeline(feature_columns: Iterable[str]) -> Pipeline:
    """构建包含预处理与 LightGBM 分类器的 Pipeline。"""
    numeric_features = [
        "Pclass",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "FamilySize",
        "IsAlone",
        "FareLog",
    ]
    categorical_features = [
        "Sex",
        "Embarked",
        "Title",
        "FamilyCategory",
        "TicketPrefix",
        "CabinDeck",
        "AgeBucket",
    ]

    missing_numeric = sorted(set(numeric_features) - set(feature_columns))
    missing_categorical = sorted(set(categorical_features) - set(feature_columns))
    if missing_numeric or missing_categorical:
        raise ValueError(
            f"缺少必要特征列：numeric={missing_numeric}, categorical={missing_categorical}"
        )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    classifier = lgb.LGBMClassifier(
        random_state=RANDOM_STATE,
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=0.1,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),  # 数据预处理：数值直通、类别独热
            ("model", classifier),  # 主模型：LightGBM 分类器
        ]
    )


def cross_validate_model(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> List[float]:
    """执行分层 K 折交叉验证并返回准确率列表。"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores: List[float] = []

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        fold_model = clone(pipeline)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions = fold_model.predict(X.iloc[valid_idx])
        score = accuracy_score(y.iloc[valid_idx], predictions)
        scores.append(score)
        print(f"[CV] Fold {fold}: accuracy={score:.4f}")

    print(f"[CV] Mean accuracy={np.mean(scores):.4f} ± {np.std(scores):.4f}")
    return scores


def save_submission(passenger_ids: pd.Series, predictions: np.ndarray) -> Path:
    """保存提交文件并返回路径。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    submission_path = OUTPUT_DIR / f"submission_lightgbm_{timestamp}.csv"
    submission = pd.DataFrame({"PassengerId": passenger_ids, "Survived": predictions.astype(int)})
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to: {submission_path}")
    return submission_path


def save_cv_report(scores: List[float], submission_path: Path) -> None:
    """将交叉验证结果记录到 JSON，便于追溯。"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "lightgbm_cv_results.json"
    report = {
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "model": "LightGBM",
        "random_state": RANDOM_STATE,
        "cv_scores": scores,
        "cv_mean": float(np.mean(scores)),
        "cv_std": float(np.std(scores)),
        "submission_path": str(submission_path),
    }
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    print(f"Cross-validation report saved to: {report_path}")


def main() -> None:
    """脚本主入口：串联读取数据、训练模型、生成提交。"""
    train_df, test_df = load_data(DATA_DIR)
    bundle = engineer_features(train_df, test_df)

    # 拆分特征与标签，准备训练
    X_train = bundle.train[bundle.feature_columns]
    y = bundle.y
    X_test = bundle.test[bundle.feature_columns]
    test_passenger_ids = bundle.test["PassengerId"]

    # 构建模型管线
    pipeline = build_pipeline(bundle.feature_columns)

    # 交叉验证评估
    cv_scores = cross_validate_model(pipeline, X_train, y)

    # 使用全量数据训练最终模型
    final_model = clone(pipeline)
    final_model.fit(X_train, y)
    test_predictions = final_model.predict(X_test)

    # 导出提交文件与评估报告
    submission_path = save_submission(test_passenger_ids, test_predictions)
    save_cv_report(cv_scores, submission_path)


if __name__ == "__main__":
    main()
