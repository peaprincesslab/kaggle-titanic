"""
Stacking 模型 + Optuna 超参搜索，生成优化后的提交文件。

复用 train_stacking.py 的特征工程与 Stacking 结构，用 Optuna 搜索：
- LightGBM：num_leaves, reg_alpha, reg_lambda, n_estimators, learning_rate
- RandomForest：max_depth
- GradientBoosting：max_depth, n_estimators
- 元学习器 LR：C

运行：python src/train_stacking_optuna.py
依赖：pip install optuna
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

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
except ImportError as exc:
    raise ImportError("请安装 lightgbm：pip install lightgbm") from exc
try:
    import optuna
except ImportError as exc:
    raise ImportError("请安装 optuna：pip install optuna") from exc

optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "titanic"
OUTPUT_DIR = PROJECT_ROOT / "submissions"
REPORTS_DIR = PROJECT_ROOT / "reports"
N_TRIALS = 40  # Optuna 试验次数，可按需增大，默认40

TITLE_REPLACEMENTS: Dict[str, str] = {
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Countess": "Royalty", "Lady": "Royalty", "Sir": "Royalty",
    "Jonkheer": "Royalty", "Don": "Royalty", "Dona": "Royalty",
    "Capt": "Officer", "Col": "Officer", "Major": "Officer",
    "Dr": "Officer", "Rev": "Clergy", "the Countess": "Royalty",
}
COMMON_TITLES = ("Mr", "Mrs", "Miss", "Master", "Officer", "Royalty", "Clergy", "Rare")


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
        raise FileNotFoundError("缺少 titanic/train.csv 或 titanic/test.csv")
    return pd.read_csv(train_path), pd.read_csv(test_path)


def extract_title(name: str) -> str:
    match = re.search(r",\s*([^\.]+)\.", str(name))
    return match.group(1).strip() if match else "Unknown"


def engineer_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> DatasetBundle:
    train = train_df.copy()
    test = test_df.copy()
    y = train.pop("Survived")
    combined = pd.concat([train, test], axis=0, ignore_index=True)

    combined["Title"] = combined["Name"].map(extract_title).replace(TITLE_REPLACEMENTS)
    combined.loc[~combined["Title"].isin(COMMON_TITLES), "Title"] = "Rare"
    combined["Surname"] = combined["Name"].str.split(",", expand=True)[0].str.strip()

    combined["FamilySize"] = combined["SibSp"] + combined["Parch"] + 1
    combined["IsAlone"] = (combined["FamilySize"] == 1).astype(int)
    combined["FamilyCategory"] = pd.cut(
        combined["FamilySize"],
        bins=[0, 1, 4, 11],
        labels=["Solo", "Small", "Large"],
        include_lowest=True,
        right=True,
    )

    ticket_group_size = combined.groupby("Ticket")["PassengerId"].transform("count")
    combined["TicketGroupSize"] = ticket_group_size
    combined["IsSharedTicket"] = (ticket_group_size > 1).astype(int)

    combined["Fare"] = combined["Fare"].fillna(combined["Fare"].median())
    combined["FareLog"] = np.log1p(combined["Fare"])
    combined["FarePerPerson"] = combined["Fare"] / combined["FamilySize"]
    fpp_median = combined.loc[np.isfinite(combined["FarePerPerson"]), "FarePerPerson"].median()
    combined.loc[~np.isfinite(combined["FarePerPerson"]), "FarePerPerson"] = fpp_median

    combined["CabinDeck"] = combined["Cabin"].fillna("Unknown").astype(str).str[0]
    combined["CabinDeck"] = combined["CabinDeck"].replace({"n": "Unknown", "N": "Unknown", "T": "Unknown"})
    embarked_mode = train_df["Embarked"].mode(dropna=True).iloc[0]
    combined["Embarked"] = combined["Embarked"].fillna(embarked_mode)

    tdf = train.assign(Title=train["Name"].map(extract_title).replace(TITLE_REPLACEMENTS))
    tdf["Title"] = tdf["Title"].where(tdf["Title"].isin(COMMON_TITLES), "Rare")
    title_age = tdf.groupby("Title")["Age"].median().to_dict()
    global_age = train_df["Age"].median()
    combined["Age"] = combined.apply(
        lambda r: r["Age"] if pd.notna(r["Age"]) else title_age.get(r["Title"], global_age),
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

    combined["FamilyId"] = combined["Surname"] + "_" + combined["FamilySize"].astype(str)
    family_counts = combined["FamilyId"].value_counts()
    rare_families = family_counts[family_counts <= 2].index
    combined.loc[combined["FamilyId"].isin(rare_families), "FamilyId"] = "SmallFamily"
    combined["TicketPrefix"] = (
        combined["Ticket"].astype(str).str.replace(r"[^A-Za-z]", "", regex=True).str.upper().replace("", "NOPREFIX")
    )
    combined.drop(columns=["Cabin", "Ticket", "Name", "Surname"], inplace=True)

    feature_columns = [
        "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Title",
        "FamilySize", "IsAlone", "FamilyCategory", "TicketGroupSize", "IsSharedTicket",
        "CabinDeck", "FareLog", "FarePerPerson", "AgeBucket", "IsChild", "FamilyId", "TicketPrefix",
    ]
    eng_train = combined.iloc[: len(train)].copy()
    eng_train["Survived"] = y.values
    eng_test = combined.iloc[len(train) :].copy()
    return DatasetBundle(train=eng_train, test=eng_test, y=y, feature_columns=feature_columns)


def build_pipeline(feature_columns: Iterable[str], params: Dict[str, Any]) -> Pipeline:
    numeric_features = [
        "Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "TicketGroupSize",
        "FareLog", "FarePerPerson", "IsAlone", "IsSharedTicket", "IsChild",
    ]
    categorical_features = [
        "Sex", "Embarked", "Title", "FamilyCategory", "CabinDeck", "AgeBucket", "FamilyId", "TicketPrefix",
    ]
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("scaler", StandardScaler())]), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    p = params
    estimators = [
        ("lr", LogisticRegression(max_iter=1000, C=p.get("lr_c", 0.5), solver="lbfgs")),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=400,
                max_depth=p["rf_max_depth"],
                min_samples_split=4,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "gb",
            GradientBoostingClassifier(
                n_estimators=p["gb_n_estimators"],
                learning_rate=0.05,
                max_depth=p["gb_max_depth"],
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "lgbm",
            lgb.LGBMClassifier(
                random_state=RANDOM_STATE,
                n_estimators=p["lgb_n_estimators"],
                learning_rate=p["lgb_learning_rate"],
                num_leaves=p["lgb_num_leaves"],
                subsample=0.85,
                colsample_bytree=0.9,
                reg_alpha=p["lgb_reg_alpha"],
                reg_lambda=p["lgb_reg_lambda"],
            ),
        ),
    ]
    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=2000, C=p["meta_c"], solver="lbfgs"),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("to_dense", FunctionTransformer(lambda x: x.toarray() if hasattr(x, "toarray") else x, accept_sparse=True)),
            ("model", stacking),
        ]
    )


def cv_mean_accuracy(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> float:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for train_idx, valid_idx in cv.split(X, y):
        m = clone(pipeline)
        m.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = m.predict(X.iloc[valid_idx])
        scores.append(accuracy_score(y.iloc[valid_idx], pred))
    return float(np.mean(scores))


def run_optuna(X: pd.DataFrame, y: pd.Series, feature_columns: List[str]) -> Tuple[Dict[str, Any], float]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "lgb_num_leaves": trial.suggest_int("lgb_num_leaves", 15, 45),
            "lgb_reg_alpha": trial.suggest_float("lgb_reg_alpha", 0.05, 0.8, log=False),
            "lgb_reg_lambda": trial.suggest_float("lgb_reg_lambda", 0.05, 0.8, log=False),
            "lgb_n_estimators": trial.suggest_int("lgb_n_estimators", 300, 700),
            "lgb_learning_rate": trial.suggest_float("lgb_learning_rate", 0.02, 0.08),
            "rf_max_depth": trial.suggest_int("rf_max_depth", 4, 8),
            "gb_max_depth": trial.suggest_int("gb_max_depth", 3, 6),
            "gb_n_estimators": trial.suggest_int("gb_n_estimators", 200, 450),
            "meta_c": trial.suggest_float("meta_c", 0.2, 1.2),
        }
        pipeline = build_pipeline(feature_columns, params)
        return cv_mean_accuracy(pipeline, X, y)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE, n_startup_trials=10))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    best_params = study.best_params.copy()
    best_params["lr_c"] = 0.5  # 未参与搜索，固定
    return best_params, study.best_value


def main() -> None:
    print("加载数据与特征工程...")
    train_df, test_df = load_data(DATA_DIR)
    bundle = engineer_features(train_df, test_df)
    X = bundle.train[bundle.feature_columns]
    y = bundle.y
    X_test = bundle.test[bundle.feature_columns]
    test_ids = bundle.test["PassengerId"]

    print(f"Optuna 搜索 (n_trials={N_TRIALS})...")
    best_params, best_cv = run_optuna(X, y, bundle.feature_columns)
    print(f"最佳 CV 准确率: {best_cv:.4f}")
    print("最佳参数:", best_params)

    print("使用最佳参数训练全量数据并预测...")
    pipeline = build_pipeline(bundle.feature_columns, best_params)
    pipeline.fit(X, y)
    pred = pipeline.predict(X_test)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    sub_path = OUTPUT_DIR / f"submission_stacking_optuna_{ts}.csv"
    pd.DataFrame({"PassengerId": test_ids, "Survived": pred.astype(int)}).to_csv(sub_path, index=False)
    print(f"提交文件已保存: {sub_path}")

    report_path = REPORTS_DIR / "stacking_optuna_results.json"
    report = {
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "best_cv_accuracy": best_cv,
        "best_params": best_params,
        "n_trials": N_TRIALS,
        "submission_path": str(sub_path),
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"报告已保存: {report_path}")


if __name__ == "__main__":
    main()
