from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


TRAIN_FILE_TEMPLATE = "train_{subset}.txt"
TEST_FILE_TEMPLATE = "test_{subset}.txt"
RUL_FILE_TEMPLATE = "RUL_{subset}.txt"


def try_import(module_name: str):
    try:
        return __import__(module_name)
    except Exception:
        return None


SKLEARN = try_import("sklearn")
XGBOOST = try_import("xgboost")
TORCH = try_import("torch")


@dataclass
class DatasetBundle:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_cols: List[str]


def build_columns() -> List[str]:
    base_cols = ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
    sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
    return base_cols + sensor_cols


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    errors = y_pred - y_true
    total = 0.0
    for err in errors:
        if err < 0:
            total += math.exp(-err / 13.0) - 1.0
        else:
            total += math.exp(err / 10.0) - 1.0
    return float(total)


def read_cmapps_file(path: Path) -> pd.DataFrame:
    cols = build_columns()
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(cols)]
    df.columns = cols
    return df


def add_train_rul(df: pd.DataFrame, max_rul: int) -> pd.DataFrame:
    max_cycles = df.groupby("unit_id")["cycle"].transform("max")
    out = df.copy()
    out["rul_raw"] = max_cycles - out["cycle"]
    out["rul"] = out["rul_raw"].clip(upper=max_rul)
    return out


def add_test_rul(test_df: pd.DataFrame, rul_path: Path, max_rul: int) -> pd.DataFrame:
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None)
    rul_series = rul_df.iloc[:, 0].reset_index(drop=True)
    max_cycles = test_df.groupby("unit_id")["cycle"].max().reset_index()
    max_cycles["final_rul"] = rul_series.values
    max_cycles["failure_cycle"] = max_cycles["cycle"] + max_cycles["final_rul"]
    merged = test_df.merge(max_cycles[["unit_id", "failure_cycle"]], on="unit_id", how="left")
    merged["rul_raw"] = merged["failure_cycle"] - merged["cycle"]
    merged["rul"] = merged["rul_raw"].clip(upper=max_rul)
    return merged.drop(columns=["failure_cycle"])


def variance_feature_selection(train_df: pd.DataFrame, feature_cols: List[str], threshold: float) -> List[str]:
    variances = train_df[feature_cols].var(ddof=0)
    selected = variances[variances > threshold].index.tolist()
    return selected


def standardize(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    mean = train_df[feature_cols].mean()
    std = train_df[feature_cols].std(ddof=0).replace(0, 1.0)

    def apply(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        scaled = ((out[feature_cols].astype(np.float32) - mean.astype(np.float32)) / std.astype(np.float32)).astype(np.float32)
        out = out.drop(columns=feature_cols)
        out = pd.concat([out, scaled], axis=1)
        return out

    return apply(train_df), apply(val_df), apply(test_df), mean, std


def split_train_val_by_unit(train_df: pd.DataFrame, val_fraction: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    unit_ids = sorted(train_df["unit_id"].unique().tolist())
    val_count = max(1, int(len(unit_ids) * val_fraction))
    val_ids = set(unit_ids[-val_count:])
    train_part = train_df[~train_df["unit_id"].isin(val_ids)].reset_index(drop=True)
    val_part = train_df[train_df["unit_id"].isin(val_ids)].reset_index(drop=True)
    return train_part, val_part


def create_windows(df: pd.DataFrame, feature_cols: List[str], window_size: int) -> Tuple[np.ndarray, np.ndarray]:
    sequences: List[np.ndarray] = []
    labels: List[float] = []
    for _, group in df.groupby("unit_id"):
        group = group.sort_values("cycle")
        values = group[feature_cols].to_numpy(dtype=np.float32)
        targets = group["rul"].to_numpy(dtype=np.float32)
        if len(group) < window_size:
            continue
        for end in range(window_size - 1, len(group)):
            start = end - window_size + 1
            sequences.append(values[start : end + 1])
            labels.append(targets[end])
    if not sequences:
        raise ValueError("样本窗口为空，请检查窗口长度或数据文件。")
    return np.stack(sequences), np.asarray(labels, dtype=np.float32)


def flatten_windows(x: np.ndarray) -> np.ndarray:
    return x.reshape(x.shape[0], -1)


class RidgeRegressionNumpy:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.coef_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        ones = np.ones((x.shape[0], 1), dtype=x.dtype)
        x_aug = np.hstack([ones, x])
        reg = np.eye(x_aug.shape[1], dtype=x.dtype) * self.alpha
        reg[0, 0] = 0.0
        lhs = x_aug.T @ x_aug + reg
        rhs = x_aug.T @ y
        self.coef_ = np.linalg.solve(lhs, rhs)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("模型尚未训练。")
        ones = np.ones((x.shape[0], 1), dtype=x.dtype)
        x_aug = np.hstack([ones, x])
        return x_aug @ self.coef_


def summarize_dataset(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, object]:
    train_cycle_stats = train_df.groupby("unit_id")["cycle"].max().describe().to_dict()
    test_cycle_stats = test_df.groupby("unit_id")["cycle"].max().describe().to_dict()
    variances = train_df[feature_cols].var(ddof=0).sort_values(ascending=False)
    return {
        "train_units": int(train_df["unit_id"].nunique()),
        "test_units": int(test_df["unit_id"].nunique()),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "selected_feature_count": int(len(feature_cols)),
        "train_cycle_stats": {k: float(v) for k, v in train_cycle_stats.items()},
        "test_cycle_stats": {k: float(v) for k, v in test_cycle_stats.items()},
        "top10_feature_variances": {k: float(v) for k, v in variances.head(10).items()},
    }


def save_feature_stats(train_df: pd.DataFrame, feature_cols: List[str], output_dir: Path) -> None:
    desc = train_df[feature_cols].describe().T
    desc["variance"] = train_df[feature_cols].var(ddof=0)
    desc = desc.sort_values("variance", ascending=False)
    desc.to_csv(output_dir / "feature_statistics.csv", encoding="utf-8-sig")


def evaluate_predictions(model_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    return {
        "model": model_name,
        "rmse": rmse(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
    }


def run_sklearn_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> List[Tuple[str, np.ndarray]]:
    if SKLEARN is None:
        return []

    from sklearn.ensemble import RandomForestRegressor

    outputs: List[Tuple[str, np.ndarray]] = []

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(x_train, y_train)
    outputs.append(("RandomForest", rf.predict(x_test)))

    if XGBOOST is not None:
        from xgboost import XGBRegressor

        xgb = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
        )
        xgb.fit(x_train, y_train)
        outputs.append(("XGBoost", xgb.predict(x_test)))
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor

        gbt = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=8,
            max_iter=300,
            random_state=42,
        )
        gbt.fit(x_train, y_train)
        outputs.append(("BoostedTrees", gbt.predict(x_test)))

    return outputs


def run_torch_lstm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> Optional[np.ndarray]:
    if TORCH is None:
        return None

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class LSTMRegressor(nn.Module):
        def __init__(self, input_size: int):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=64,
                num_layers=2,
                dropout=0.2,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    train_ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_x = torch.tensor(x_val, dtype=torch.float32, device=device)
    test_x = torch.tensor(x_test, dtype=torch.float32, device=device)
    val_y = torch.tensor(y_val, dtype=torch.float32, device=device)

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    model = LSTMRegressor(input_size=x_train.shape[-1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    best_state = None
    best_val_rmse = float("inf")

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(val_x)
            val_metric = torch.sqrt(torch.mean((val_pred - val_y) ** 2)).item()
        print(f"[LSTM] epoch={epoch + 1}/{epochs} val_rmse={val_metric:.4f}")
        if val_metric < best_val_rmse:
            best_val_rmse = val_metric
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        return None

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(test_x).cpu().numpy()
    return pred


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="C-MAPSS FD001 剩余寿命分析脚本")
    parser.add_argument("--data-dir", type=Path, required=True, help="数据目录，需包含 train_FD001.txt / test_FD001.txt / RUL_FD001.txt")
    parser.add_argument("--subset", default="FD001", help="子数据集名称，默认 FD001")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"), help="结果输出目录")
    parser.add_argument("--window-size", type=int, default=30, help="滑动窗口长度")
    parser.add_argument("--max-rul", type=int, default=125, help="RUL截断上限")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="验证集发动机比例")
    parser.add_argument("--variance-threshold", type=float, default=1e-8, help="方差筛选阈值")
    parser.add_argument("--ridge-alpha", type=float, default=1.0, help="线性回归岭正则系数")
    parser.add_argument("--lstm-epochs", type=int, default=12, help="LSTM训练轮数")
    parser.add_argument("--lstm-batch-size", type=int, default=128, help="LSTM批大小")
    parser.add_argument("--lstm-lr", type=float, default=1e-3, help="LSTM学习率")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = args.data_dir / TRAIN_FILE_TEMPLATE.format(subset=args.subset)
    test_path = args.data_dir / TEST_FILE_TEMPLATE.format(subset=args.subset)
    rul_path = args.data_dir / RUL_FILE_TEMPLATE.format(subset=args.subset)

    for path in [train_path, test_path, rul_path]:
        if not path.exists():
            raise FileNotFoundError(f"未找到数据文件：{path}")

    raw_train = read_cmapps_file(train_path)
    raw_test = read_cmapps_file(test_path)

    train_df = add_train_rul(raw_train, args.max_rul)
    test_df = add_test_rul(raw_test, rul_path, args.max_rul)

    candidate_features = [c for c in train_df.columns if c.startswith("setting_") or c.startswith("sensor_")]
    selected_features = variance_feature_selection(train_df, candidate_features, args.variance_threshold)

    summary = summarize_dataset(train_df, test_df, selected_features)
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_feature_stats(train_df, selected_features, output_dir)

    train_part, val_part = split_train_val_by_unit(train_df, args.val_fraction)
    train_std, val_std, test_std, mean, std = standardize(train_part, val_part, test_df, selected_features)
    pd.DataFrame({"feature": selected_features, "mean": mean.values, "std": std.values}).to_csv(
        output_dir / "standardization_parameters.csv",
        index=False,
        encoding="utf-8-sig",
    )

    x_train_seq, y_train = create_windows(train_std, selected_features, args.window_size)
    x_val_seq, y_val = create_windows(val_std, selected_features, args.window_size)
    x_test_seq, y_test = create_windows(test_std, selected_features, args.window_size)

    x_train_flat = flatten_windows(x_train_seq)
    x_val_flat = flatten_windows(x_val_seq)
    x_test_flat = flatten_windows(x_test_seq)

    results: List[Dict[str, object]] = []

    ridge = RidgeRegressionNumpy(alpha=args.ridge_alpha)
    ridge.fit(x_train_flat, y_train)
    ridge_pred = ridge.predict(x_test_flat)
    results.append(evaluate_predictions("RidgeLinear", y_test, ridge_pred))
    pd.DataFrame({"y_true": y_test, "y_pred": ridge_pred}).to_csv(
        output_dir / "predictions_ridge_linear.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if SKLEARN is None:
        print("未检测到 scikit-learn，已跳过随机森林与BoostedTrees/XGBoost。")
    else:
        tree_outputs = run_sklearn_models(
            x_train=np.vstack([x_train_flat, x_val_flat]),
            y_train=np.concatenate([y_train, y_val]),
            x_test=x_test_flat,
            y_test=y_test,
        )
        for name, pred in tree_outputs:
            results.append(evaluate_predictions(name, y_test, pred))
            pd.DataFrame({"y_true": y_test, "y_pred": pred}).to_csv(
                output_dir / f"predictions_{name.lower()}.csv",
                index=False,
                encoding="utf-8-sig",
            )

    if TORCH is None:
        print("未检测到 PyTorch，已跳过 LSTM 训练。")
    else:
        lstm_pred = run_torch_lstm(
            x_train=x_train_seq,
            y_train=y_train,
            x_val=x_val_seq,
            y_val=y_val,
            x_test=x_test_seq,
            epochs=args.lstm_epochs,
            batch_size=args.lstm_batch_size,
            learning_rate=args.lstm_lr,
        )
        if lstm_pred is not None:
            results.append(evaluate_predictions("LSTM", y_test, lstm_pred))
            pd.DataFrame({"y_true": y_test, "y_pred": lstm_pred}).to_csv(
                output_dir / "predictions_lstm.csv",
                index=False,
                encoding="utf-8-sig",
            )

    results_df = pd.DataFrame(results).sort_values("rmse")
    results_df.to_csv(output_dir / "model_results.csv", index=False, encoding="utf-8-sig")

    print("\n===== 数据集摘要 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n===== 模型结果 =====")
    print(results_df.to_string(index=False))
    print(f"\n结果文件已输出到：{output_dir.resolve()}")


if __name__ == "__main__":
    main()
