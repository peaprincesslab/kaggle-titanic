"""
Train an ensemble (stacking) model for the Kaggle Titanic competition.

本脚本在原 LightGBM 方案基础上进行了改进：
- 丰富特征工程：增加票号分组规模、按人均票价、儿童标签等信号；
- 采用多模型堆叠：逻辑回归、随机森林、梯度提升、LightGBM；
- 使用 5 折分层交叉验证评估，并输出详细报告；
- 自动生成提交文件，方便直接上传 Kaggle。

运行方式：
    python src/train_stacking.py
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
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover - better error for missing dependency
    raise ImportError(
        "LightGBM 未安装。请先执行 `pip install lightgbm` 或 `pip install -r requirements.txt`。"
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

COMMON_TITLES: Tuple[str, ...] = (
    "Mr",
    "Mrs",
    "Miss",
    "Master",
    "Officer",
    "Royalty",
    "Clergy",
    "Rare",
)


@dataclass
class DatasetBundle:
    train: pd.DataFrame
    test: pd.DataFrame
    y: pd.Series
    feature_columns: List[str]


def load_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("缺少 Titanic 原始数据，请确认 `titanic/` 目录下存在 train.csv 与 test.csv。")
    return pd.read_csv(train_path), pd.read_csv(test_path)


def extract_title(name: str) -> str:
    match = re.search(r",\s*([^\.]+)\.", name)
    return match.group(1).strip() if match else "Unknown"


def engineer_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> DatasetBundle:
    """Feature engineering with richer handcrafted signals."""
    train = train_df.copy()
    test = test_df.copy()
    y = train.pop("Survived")

    combined = pd.concat([train, test], axis=0, ignore_index=True)

    # 基础特征
    combined["Title"] = combined["Name"].map(extract_title).replace(TITLE_REPLACEMENTS)
    combined.loc[~combined["Title"].isin(COMMON_TITLES), "Title"] = "Rare"

    # 姓氏提取，用于家庭分组
    combined["Surname"] = combined["Name"].str.split(",", expand=True)[0].str.strip()

    # 家庭与票务特征
    combined["FamilySize"] = combined["SibSp"] + combined["Parch"] + 1
    combined["IsAlone"] = (combined["FamilySize"] == 1).astype(int)
    combined["FamilyCategory"] = pd.cut(
        combined["FamilySize"],
        bins=[0, 1, 4, 11],
        labels=["Solo", "Small", "Large"],
        include_lowest=True,
        right=True,
    )

    # 同票人数（体现同行关系）
    ticket_group_size = combined.groupby("Ticket")["PassengerId"].transform("count")
    combined["TicketGroupSize"] = ticket_group_size
    combined["IsSharedTicket"] = (ticket_group_size > 1).astype(int)

    # 票价处理
    combined["Fare"] = combined["Fare"].fillna(combined["Fare"].median())
    combined["FareLog"] = np.log1p(combined["Fare"])
    combined["FarePerPerson"] = combined["Fare"] / combined["FamilySize"]
    fare_per_person_median = combined.loc[np.isfinite(combined["FarePerPerson"]), "FarePerPerson"].median()
    combined.loc[~np.isfinite(combined["FarePerPerson"]), "FarePerPerson"] = fare_per_person_median

    # 舱位甲板
    combined["CabinDeck"] = combined["Cabin"].fillna("Unknown").astype(str).str[0]
    combined["CabinDeck"] = combined["CabinDeck"].replace({"n": "Unknown", "N": "Unknown", "T": "Unknown"})

    # Embarked 众数填补
    embarked_mode = train_df["Embarked"].mode(dropna=True).iloc[0]
    combined["Embarked"] = combined["Embarked"].fillna(embarked_mode)

    # 年龄填补：按 Title 中位数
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
        if pd.notna(row["Age"])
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
    combined["IsChild"] = (combined["Age"] < 14).astype(int)

    # 家庭 ID：姓氏 + 家庭规模，限制稀有类别数量
    combined["FamilyId"] = combined["Surname"] + "_" + combined["FamilySize"].astype(str)
    family_counts = combined["FamilyId"].value_counts()
    rare_families = family_counts[family_counts <= 2].index
    combined.loc[combined["FamilyId"].isin(rare_families), "FamilyId"] = "SmallFamily"

    # Ticket 前缀
    combined["TicketPrefix"] = (
        combined["Ticket"]
        .astype(str)
        .str.replace(r"[^A-Za-z]", "", regex=True)
        .str.upper()
        .replace("", "NOPREFIX")
    )

    # 清理无用列
    combined.drop(columns=["Cabin", "Ticket", "Name", "Surname"], inplace=True)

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
        "TicketGroupSize",
        "IsSharedTicket",
        "CabinDeck",
        "FareLog",
        "FarePerPerson",
        "AgeBucket",
        "IsChild",
        "FamilyId",
        "TicketPrefix",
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
    numeric_features = [
        "Pclass",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "FamilySize",
        "TicketGroupSize",
        "FareLog",
        "FarePerPerson",
        "IsAlone",
        "IsSharedTicket",
        "IsChild",
    ]
    categorical_features = [
        "Sex",
        "Embarked",
        "Title",
        "FamilyCategory",
        "CabinDeck",
        "AgeBucket",
        "FamilyId",
        "TicketPrefix",
    ]

    missing_numeric = sorted(set(numeric_features) - set(feature_columns))
    missing_categorical = sorted(set(categorical_features) - set(feature_columns))
    if missing_numeric or missing_categorical:
        raise ValueError(
            f"缺少必要特征列：numeric={missing_numeric}, categorical={missing_categorical}"
        )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("scaler", StandardScaler())]), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    estimators = [
        (
            "lr",
            LogisticRegression(
                max_iter=1000,
                C=0.5,
                class_weight=None,
                solver="lbfgs",
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=400,
                max_depth=6,
                min_samples_split=4,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "gb",
            GradientBoostingClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "lgbm",
            lgb.LGBMClassifier(
                random_state=RANDOM_STATE,
                n_estimators=600,
                learning_rate=0.03,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.9,
                reg_alpha=0.1,
                reg_lambda=0.1,
            ),
        ),
    ]

    stacking_clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=2000, C=0.5, solver="lbfgs"),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "to_dense",
                FunctionTransformer(
                    lambda x: x.toarray() if hasattr(x, "toarray") else x,
                    accept_sparse=True,
                ),
            ),
            ("model", stacking_clf),
        ]
    )


def cross_validate_model(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> List[float]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores: List[float] = []
    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        fold_model = clone(pipeline)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions = fold_model.predict(X.iloc[valid_idx])
        score = accuracy_score(y.iloc[valid_idx], predictions)
        scores.append(score)
        print(f"[CV-Stacking] Fold {fold}: accuracy={score:.4f}")
    print(f"[CV-Stacking] Mean accuracy={np.mean(scores):.4f} ± {np.std(scores):.4f}")
    return scores


def save_submission(passenger_ids: pd.Series, predictions: np.ndarray, tag: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    submission_path = OUTPUT_DIR / f"submission_{tag}_{timestamp}.csv"
    pd.DataFrame({"PassengerId": passenger_ids, "Survived": predictions.astype(int)}).to_csv(
        submission_path, index=False
    )
    print(f"Submission saved to: {submission_path}")
    return submission_path


def save_cv_report(scores: List[float], submission_path: Path, tag: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"{tag}_cv_results.json"
    report = {
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "model": f"Stacking({tag})",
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
    train_df, test_df = load_data(DATA_DIR)
    bundle = engineer_features(train_df, test_df)

    X_train = bundle.train[bundle.feature_columns]
    y = bundle.y
    X_test = bundle.test[bundle.feature_columns]
    test_passenger_ids = bundle.test["PassengerId"]

    pipeline = build_pipeline(bundle.feature_columns)

    cv_scores = cross_validate_model(pipeline, X_train, y)

    final_model = clone(pipeline)
    final_model.fit(X_train, y)
    test_predictions = final_model.predict(X_test)

    tag = "stacking"
    submission_path = save_submission(test_passenger_ids, test_predictions, tag)
    save_cv_report(cv_scores, submission_path, tag)


if __name__ == "__main__":
    main()
