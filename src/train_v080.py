"""
Titanic 竞赛 v0.80 方案：冲击 Kaggle Public Score 0.80

策略（整合 Stacking + Optimized 优势）：
1. 特征：采用 Stacking 的丰富特征，但移除 FamilyId、TicketPrefix 等高基数易过拟合项；
2. 目标编码：对 Sex、Title、Pclass、CabinDeck、Embarked、AgeBucket、FamilyCategory 做 CV 内目标编码；
3. 四模型融合：LightGBM + XGBoost + CatBoost + GradientBoosting，适度正则化；
4. 输出全量融合 + 多折 Blending 两种提交文件。

依赖：pip install lightgbm xgboost catboost
运行：python src/train_v080.py
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

try:
    import lightgbm as lgb
except ImportError as exc:
    raise ImportError("请安装 lightgbm：pip install lightgbm") from exc
try:
    import xgboost as xgb
except ImportError as exc:
    raise ImportError("请安装 xgboost：pip install xgboost") from exc
try:
    import catboost as cb
except ImportError as exc:
    raise ImportError("请安装 catboost：pip install catboost") from exc


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "titanic"
OUTPUT_DIR = PROJECT_ROOT / "submissions"
REPORTS_DIR = PROJECT_ROOT / "reports"
TE_SMOOTHING = 10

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
    te_columns: List[str]
    numeric_columns: List[str]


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
    """丰富特征，剔除 FamilyId、TicketPrefix 等高基数项。"""
    train = train_df.copy()
    test = test_df.copy()
    y = train.pop("Survived")

    combined = pd.concat([train, test], axis=0, ignore_index=True)

    combined["Title"] = combined["Name"].map(extract_title).replace(TITLE_REPLACEMENTS)
    combined.loc[~combined["Title"].isin(COMMON_TITLES), "Title"] = "Rare"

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

    combined["Fare"] = combined["Fare"].fillna(train_df["Fare"].median())
    combined["FareLog"] = np.log1p(combined["Fare"])
    combined["FarePerPerson"] = combined["Fare"] / combined["FamilySize"]
    fpp_median = combined.loc[np.isfinite(combined["FarePerPerson"]), "FarePerPerson"].median()
    combined.loc[~np.isfinite(combined["FarePerPerson"]), "FarePerPerson"] = fpp_median

    combined["CabinDeck"] = combined["Cabin"].fillna("Unknown").astype(str).str[0]
    combined["CabinDeck"] = combined["CabinDeck"].replace({"n": "Unknown", "N": "Unknown", "T": "Unknown", "": "Unknown"})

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

    combined = combined.drop(columns=["Cabin", "Ticket", "Name"])

    te_columns = ["Sex", "Title", "Pclass", "CabinDeck", "Embarked", "AgeBucket", "FamilyCategory"]
    numeric_columns = ["Age", "SibSp", "Parch", "Fare", "FamilySize", "TicketGroupSize", "FareLog", "FarePerPerson", "IsAlone", "IsSharedTicket", "IsChild"]
    feature_columns = te_columns + numeric_columns

    eng_train = combined.iloc[: len(train)].copy()
    eng_train["Survived"] = y.values
    eng_test = combined.iloc[len(train) :].copy()

    return DatasetBundle(
        train=eng_train,
        test=eng_test,
        y=y,
        feature_columns=feature_columns,
        te_columns=te_columns,
        numeric_columns=numeric_columns,
    )


def target_encode_fit(X_train: pd.DataFrame, y_train: pd.Series, te_columns: List[str], smoothing: int) -> Dict[str, Dict]:
    global_mean = float(y_train.mean())
    mappers: Dict[str, Dict] = {}
    for col in te_columns:
        agg = pd.DataFrame({"x": X_train[col], "y": y_train}).groupby("x", observed=True).agg(mean=("y", "mean"), count=("y", "count"))
        smoothed = (agg["count"] * agg["mean"] + smoothing * global_mean) / (agg["count"] + smoothing)
        mappers[col] = smoothed.to_dict()
        mappers[col]["__global__"] = global_mean
    return mappers


def target_encode_transform(X: pd.DataFrame, mappers: Dict[str, Dict], te_columns: List[str]) -> pd.DataFrame:
    out = X.copy()
    for col in te_columns:
        mp = mappers[col]
        g = mp["__global__"]
        raw = out[col].astype(object)
        out[col] = raw.map(lambda v: mp.get(v, g) if pd.notna(v) else g).fillna(g).astype(float)
    return out


def build_models():
    """四模型，适度正则化（介于 Stacking 与 Optimized 之间）。"""
    return [
        ("lgb", lgb.LGBMClassifier(
            random_state=RANDOM_STATE,
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=20,
            min_child_samples=15,
            subsample=0.82,
            colsample_bytree=0.88,
            reg_alpha=0.2,
            reg_lambda=0.2,
        )),
        ("xgb", xgb.XGBClassifier(
            random_state=RANDOM_STATE,
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=3,
            subsample=0.82,
            colsample_bytree=0.88,
            reg_alpha=0.2,
            reg_lambda=0.2,
        )),
        ("cb", cb.CatBoostClassifier(
            random_state=RANDOM_STATE,
            iterations=400,
            learning_rate=0.05,
            depth=5,
            l2_leaf_reg=3,
            verbose=0,
        )),
        ("gb", GradientBoostingClassifier(
            random_state=RANDOM_STATE,
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
        )),
    ]


def cross_validate_and_predict(bundle: DatasetBundle, n_splits: int = 5) -> Tuple[List[float], np.ndarray]:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    X = bundle.train[bundle.feature_columns]
    y = bundle.y
    X_test = bundle.test[bundle.feature_columns]

    scores: List[float] = []
    test_preds: List[np.ndarray] = []

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr = y.iloc[tr_idx]

        mappers = target_encode_fit(X_tr, y_tr, bundle.te_columns, TE_SMOOTHING)
        X_tr_enc = target_encode_transform(X_tr, mappers, bundle.te_columns)
        X_val_enc = target_encode_transform(X_val, mappers, bundle.te_columns)
        X_test_enc = target_encode_transform(X_test, mappers, bundle.te_columns)

        fold_preds: List[np.ndarray] = []
        for _, model in build_models():
            m = clone(model)
            m.fit(X_tr_enc, y_tr)
            fold_preds.append(m.predict_proba(X_val_enc)[:, 1])

        prob_avg = np.mean(fold_preds, axis=0)
        pred_val = (prob_avg >= 0.5).astype(int)
        acc = accuracy_score(y.iloc[val_idx], pred_val)
        scores.append(acc)
        print(f"[CV-v080] Fold {fold}: accuracy={acc:.4f}")

        test_fold_preds = []
        for _, model in build_models():
            m = clone(model)
            m.fit(X_tr_enc, y_tr)
            test_fold_preds.append(m.predict_proba(X_test_enc)[:, 1])
        test_preds.append(np.mean(test_fold_preds, axis=0))

    print(f"[CV-v080] Mean accuracy={np.mean(scores):.4f} ± {np.std(scores):.4f}")
    test_prob = np.mean(test_preds, axis=0)
    test_pred = (test_prob >= 0.5).astype(int)
    return scores, test_pred


def train_final_and_predict(bundle: DatasetBundle) -> np.ndarray:
    X = bundle.train[bundle.feature_columns]
    y = bundle.y
    X_test = bundle.test[bundle.feature_columns]

    mappers = target_encode_fit(X, y, bundle.te_columns, TE_SMOOTHING)
    X_enc = target_encode_transform(X, mappers, bundle.te_columns)
    X_test_enc = target_encode_transform(X_test, mappers, bundle.te_columns)

    test_preds = []
    for _, model in build_models():
        m = clone(model)
        m.fit(X_enc, y)
        test_preds.append(m.predict_proba(X_test_enc)[:, 1])

    prob_avg = np.mean(test_preds, axis=0)
    return (prob_avg >= 0.5).astype(int)


def save_submission(passenger_ids: pd.Series, predictions: np.ndarray, tag: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"submission_{tag}_{ts}.csv"
    pd.DataFrame({"PassengerId": passenger_ids, "Survived": predictions}).to_csv(path, index=False)
    print(f"提交文件已保存: {path}")
    return path


def save_report(scores: List[float], submission_path: Path, tag: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"{tag}_cv_results.json"
    report = {
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "model": tag,
        "random_state": RANDOM_STATE,
        "cv_scores": scores,
        "cv_mean": float(np.mean(scores)),
        "cv_std": float(np.std(scores)),
        "submission_path": str(submission_path),
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"交叉验证报告已保存: {report_path}")


def main() -> None:
    train_df, test_df = load_data(DATA_DIR)
    bundle = engineer_features(train_df, test_df)

    print("--- 交叉验证 + 多折 Blending ---")
    cv_scores, test_pred_blend = cross_validate_and_predict(bundle)

    print("--- 全量数据训练 + 四模型融合 ---")
    test_pred_final = train_final_and_predict(bundle)

    tag = "v080"
    path_blend = save_submission(bundle.test["PassengerId"], test_pred_blend, f"{tag}_blend")
    path_final = save_submission(bundle.test["PassengerId"], test_pred_final, tag)
    save_report(cv_scores, path_final, tag)

    print("已生成 submission_v080_*.csv 与 submission_v080_blend_*.csv，建议优先提交全量融合版本。")


if __name__ == "__main__":
    main()
