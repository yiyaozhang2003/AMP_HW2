import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import ParameterGrid
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import learning_curve
from sklearn.model_selection import validation_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise SystemExit("xgboost is not installed. Run `pip install -r requirements.txt` first.") from exc


RANDOM_STATE = 42
ARTIFACTS_DIR = Path("artifacts")
CSV_OUTPUT_DIR = Path("output_csv")
CV_SPLITS = 3
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "auc_pr": "average_precision",
}


# --------------------------------------------------
# Data Loading And Shared Helpers
# --------------------------------------------------


def load_split(split_path):
    # Read one saved split and separate features from the target column.
    df = pd.read_csv(split_path)
    if "target" not in df.columns:
        raise ValueError(f"`target` column missing in {split_path}")
    X = df.drop(columns=["target"]).copy()
    y = df["target"].astype(int).copy()
    return X, y


def build_xgb_preprocessor(numeric_features, categorical_features):
    # Impute and one-hot encode features for XGBoost without feature scaling.
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def build_mlp_preprocessor(numeric_features, categorical_features):
    # Impute, one-hot encode, and standardize numeric features for the MLP.
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def evaluate_predictions(y_true, y_pred, y_score):
    # Compute the assignment metrics from predictions.
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc_pr": average_precision_score(y_true, y_score),
    }


def json_ready(metrics):
    # Convert NumPy scalar values into regular Python values for JSON output.
    cleaned = {}
    for key, value in metrics.items():
        if isinstance(value, (np.floating, np.integer)):
            cleaned[key] = value.item()
        else:
            cleaned[key] = value
    return cleaned


def drop_high_missing_columns(X_train, X_val, X_test, threshold=0.4):
    # Drop columns whose training-set missing rate is above the given threshold.
    missing_ratio = X_train.isna().mean()
    columns_to_drop = missing_ratio[missing_ratio > threshold].index.tolist()

    X_train_filtered = X_train.drop(columns=columns_to_drop).copy()
    X_val_filtered = X_val.drop(columns=columns_to_drop).copy()
    X_test_filtered = X_test.drop(columns=columns_to_drop).copy()

    return X_train_filtered, X_val_filtered, X_test_filtered, columns_to_drop


def save_cross_val_scores(model_name, scores, output_dir):
    # Save per-fold cross-validation scores for one model family.
    pd.DataFrame(
        {
            "fold": list(range(1, len(scores) + 1)),
            "auc_pr": scores,
        }
    ).to_csv(output_dir / f"{model_name}_cross_val_scores.csv", index=False)


def save_learning_curve_results(model_name, estimator, X, y, output_dir):
    # Save sklearn learning_curve results for one fitted estimator family.
    train_sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        cv=StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        scoring="average_precision",
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=-1,
    )

    pd.DataFrame(
        {
            "train_size": train_sizes,
            "train_score_mean": train_scores.mean(axis=1),
            "train_score_std": train_scores.std(axis=1),
            "val_score_mean": val_scores.mean(axis=1),
            "val_score_std": val_scores.std(axis=1),
        }
    ).to_csv(output_dir / f"{model_name}_learning_curve.csv", index=False)


def save_validation_curve_results(model_name, estimator, X, y, param_name, param_range, output_dir):
    # Save sklearn validation_curve results for one chosen hyperparameter.
    train_scores, val_scores = validation_curve(
        estimator,
        X,
        y,
        param_name=param_name,
        param_range=param_range,
        cv=StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        scoring="average_precision",
        n_jobs=-1,
    )

    pd.DataFrame(
        {
            "param_value": [str(value) for value in param_range],
            "train_score_mean": train_scores.mean(axis=1),
            "train_score_std": train_scores.std(axis=1),
            "val_score_mean": val_scores.mean(axis=1),
            "val_score_std": val_scores.std(axis=1),
        }
    ).to_csv(output_dir / f"{model_name}_validation_curve.csv", index=False)


# --------------------------------------------------
# Training Section
# --------------------------------------------------


def train_xgb(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    numeric_features,
    categorical_features,
    output_dir,
):
    # Tune XGBoost with GridSearchCV and save additional sklearn validation artifacts.
    print("Starting XGBoost training...")
    preprocessor = build_xgb_preprocessor(numeric_features, categorical_features)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    param_grid = {
        "learning_rate": [0.01, 0.1, 0.3],
        "n_estimators": [200, 350],
        "max_depth": [3, 5, 7],
        "subsample": [0.6, 0.8, 1.0],
        "reg_alpha": [0.0, 0.1],
        "reg_lambda": [1.0, 3.0],
    }

    base_estimator = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        estimator=base_estimator,
        param_grid=param_grid,
        scoring=SCORING,
        refit="auc_pr",
        cv=cv,
        n_jobs=-1,
        verbose=3,
        return_train_score=True,
    )

    grid_search.fit(X_train_processed, y_train)
    best_params = grid_search.best_params_
    print(f"[XGBoost] Best GridSearchCV params: {best_params}")

    results_df = pd.DataFrame(
        {
            "learning_rate": grid_search.cv_results_["param_learning_rate"],
            "n_estimators": grid_search.cv_results_["param_n_estimators"],
            "max_depth": grid_search.cv_results_["param_max_depth"],
            "subsample": grid_search.cv_results_["param_subsample"],
            "reg_alpha": grid_search.cv_results_["param_reg_alpha"],
            "reg_lambda": grid_search.cv_results_["param_reg_lambda"],
            "accuracy": grid_search.cv_results_["mean_test_accuracy"],
            "precision": grid_search.cv_results_["mean_test_precision"],
            "recall": grid_search.cv_results_["mean_test_recall"],
            "f1": grid_search.cv_results_["mean_test_f1"],
            "auc_pr": grid_search.cv_results_["mean_test_auc_pr"],
            "training_time_sec": grid_search.cv_results_["mean_fit_time"],
            "rank_test_score": grid_search.cv_results_["rank_test_auc_pr"],
        }
    ).sort_values(by="auc_pr", ascending=False)
    results_df.to_csv(output_dir / "xgb_search_results.csv", index=False)
    pd.DataFrame(grid_search.cv_results_).to_csv(output_dir / "xgb_gridsearchcv_results.csv", index=False)

    cross_val_scores = cross_val_score(
        grid_search.best_estimator_,
        X_train_processed,
        y_train,
        cv=cv,
        scoring="average_precision",
        n_jobs=-1,
    )
    save_cross_val_scores("xgb", cross_val_scores, output_dir)
    save_learning_curve_results("xgb", grid_search.best_estimator_, X_train_processed, y_train, output_dir)
    save_validation_curve_results(
        "xgb",
        base_estimator,
        X_train_processed,
        y_train,
        "learning_rate",
        [0.01, 0.1, 0.3],
        output_dir,
    )

    best_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        early_stopping_rounds=30,
        n_jobs=-1,
        **best_params,
    )
    fit_start = time.perf_counter()
    best_model.fit(
        X_train_processed,
        y_train,
        eval_set=[(X_train_processed, y_train), (X_val_processed, y_val)],
        verbose=False,
    )
    fit_elapsed = time.perf_counter() - fit_start

    evals_result = best_model.evals_result()
    pd.DataFrame(
        {
            "round": list(range(1, len(evals_result["validation_0"]["logloss"]) + 1)),
            "train_logloss": evals_result["validation_0"]["logloss"],
            "val_logloss": evals_result["validation_1"]["logloss"],
        }
    ).to_csv(output_dir / "xgb_training_curve.csv", index=False)

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": best_model.feature_importances_,
        }
    ).sort_values(by="importance", ascending=False)
    importance_df.to_csv(output_dir / "xgb_feature_importance.csv", index=False)

    test_scores = best_model.predict_proba(X_test_processed)[:, 1]
    test_preds = (test_scores >= 0.5).astype(int)
    final_metrics = evaluate_predictions(y_test, test_preds, test_scores)
    final_metrics.update(best_params)
    final_metrics["training_time_sec"] = fit_elapsed
    final_metrics["model"] = "GBDT (XGBoost)"
    final_metrics["dataset"] = "Home Credit Default Risk"
    print("Finished XGBoost training.")

    return json_ready(final_metrics), results_df


def train_mlp(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    numeric_features,
    categorical_features,
    output_dir,
):
    # Tune the MLP with GridSearchCV and save additional sklearn validation artifacts.
    print("Starting MLP training...")
    preprocessor = build_mlp_preprocessor(numeric_features, categorical_features)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    param_grid = {
        "hidden_layer_sizes": [(64,), (128, 64), (256, 128, 64)],
        "activation": ["relu", "tanh"],
        "learning_rate_init": [0.001, 0.01, 0.1],
        "max_iter": [50, 200, 1000],
    }

    base_estimator = MLPClassifier(
        solver="adam",
        random_state=RANDOM_STATE,
        early_stopping=True,
        n_iter_no_change=20,
        validation_fraction=0.1,
        batch_size=256,
    )
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        estimator=base_estimator,
        param_grid=param_grid,
        scoring=SCORING,
        refit="auc_pr",
        cv=cv,
        n_jobs=-1,
        verbose=3,
        return_train_score=True,
    )

    grid_search.fit(X_train_processed, y_train)
    best_params = grid_search.best_params_
    print(f"[MLP] Best GridSearchCV params: {best_params}")

    results_df = pd.DataFrame(
        {
            "hidden_layer_sizes": grid_search.cv_results_["param_hidden_layer_sizes"],
            "activation": grid_search.cv_results_["param_activation"],
            "learning_rate_init": grid_search.cv_results_["param_learning_rate_init"],
            "max_iter": grid_search.cv_results_["param_max_iter"],
            "accuracy": grid_search.cv_results_["mean_test_accuracy"],
            "precision": grid_search.cv_results_["mean_test_precision"],
            "recall": grid_search.cv_results_["mean_test_recall"],
            "f1": grid_search.cv_results_["mean_test_f1"],
            "auc_pr": grid_search.cv_results_["mean_test_auc_pr"],
            "training_time_sec": grid_search.cv_results_["mean_fit_time"],
            "rank_test_score": grid_search.cv_results_["rank_test_auc_pr"],
        }
    ).sort_values(by="auc_pr", ascending=False)
    results_df.to_csv(output_dir / "mlp_search_results.csv", index=False)
    pd.DataFrame(grid_search.cv_results_).to_csv(output_dir / "mlp_gridsearchcv_results.csv", index=False)

    cross_val_scores = cross_val_score(
        grid_search.best_estimator_,
        X_train_processed,
        y_train,
        cv=cv,
        scoring="average_precision",
        n_jobs=-1,
    )
    save_cross_val_scores("mlp", cross_val_scores, output_dir)
    save_learning_curve_results("mlp", grid_search.best_estimator_, X_train_processed, y_train, output_dir)
    save_validation_curve_results(
        "mlp",
        base_estimator,
        X_train_processed,
        y_train,
        "learning_rate_init",
        [0.001, 0.01, 0.1],
        output_dir,
    )

    best_model = MLPClassifier(
        solver="adam",
        random_state=RANDOM_STATE,
        early_stopping=True,
        n_iter_no_change=20,
        validation_fraction=0.1,
        batch_size=256,
        **best_params,
    )
    fit_start = time.perf_counter()
    best_model.fit(X_train_processed, y_train)
    fit_elapsed = time.perf_counter() - fit_start

    pd.DataFrame(
        {
            "iteration": list(range(1, len(best_model.loss_curve_) + 1)),
            "training_loss": best_model.loss_curve_,
        }
    ).to_csv(output_dir / "mlp_loss_curve.csv", index=False)

    test_scores = best_model.predict_proba(X_test_processed)[:, 1]
    test_preds = (test_scores >= 0.5).astype(int)
    final_metrics = evaluate_predictions(y_test, test_preds, test_scores)
    final_metrics.update(best_params)
    final_metrics["training_time_sec"] = fit_elapsed
    final_metrics["hidden_layer_sizes"] = str(final_metrics["hidden_layer_sizes"])
    final_metrics["model"] = "MLP"
    final_metrics["dataset"] = "Home Credit Default Risk"
    print("Finished MLP training.")

    return json_ready(final_metrics), results_df


# --------------------------------------------------
# Main Runner
# --------------------------------------------------


def main():
    # Run training only and save raw model outputs for later evaluation/plotting.
    CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("---------------- Training Setup ----------------")
    print("Loading train/validation/test splits...")

    X_train, y_train = load_split(ARTIFACTS_DIR / "train.csv")
    X_val, y_val = load_split(ARTIFACTS_DIR / "val.csv")
    X_test, y_test = load_split(ARTIFACTS_DIR / "test.csv")
    print(f"Train rows: {len(X_train)}, Validation rows: {len(X_val)}, Test rows: {len(X_test)}")

    X_train, X_val, X_test, dropped_columns = drop_high_missing_columns(X_train, X_val, X_test, threshold=0.4)
    print(f"Dropped {len(dropped_columns)} columns with missing rate > 0.4")

    numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [col for col in X_train.columns if col not in numeric_features]
    print(
        f"Numeric features: {len(numeric_features)}, "
        f"Categorical features: {len(categorical_features)}"
    )

    print("\n---------------- Model Training ----------------")
    xgb_metrics, xgb_results = train_xgb(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        numeric_features,
        categorical_features,
        CSV_OUTPUT_DIR,
    )
    mlp_metrics, mlp_results = train_mlp(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        numeric_features,
        categorical_features,
        CSV_OUTPUT_DIR,
    )

    (CSV_OUTPUT_DIR / "xgb_metrics.json").write_text(json.dumps(xgb_metrics, indent=2), encoding="utf-8")
    (CSV_OUTPUT_DIR / "mlp_metrics.json").write_text(json.dumps(mlp_metrics, indent=2), encoding="utf-8")
    (CSV_OUTPUT_DIR / "dropped_columns.json").write_text(json.dumps(dropped_columns, indent=2), encoding="utf-8")

    xgb_all = xgb_results.copy()
    xgb_all["model_family"] = "GBDT (XGBoost)"
    mlp_all = mlp_results.copy()
    mlp_all["model_family"] = "MLP"
    all_model_metrics = pd.concat([xgb_all, mlp_all], ignore_index=True, sort=False)
    all_model_metrics.to_csv(CSV_OUTPUT_DIR / "all_model_metrics.csv", index=False)

    print("\nSaved training outputs:")
    print(CSV_OUTPUT_DIR / "xgb_metrics.json")
    print(CSV_OUTPUT_DIR / "mlp_metrics.json")
    print(CSV_OUTPUT_DIR / "dropped_columns.json")
    print(CSV_OUTPUT_DIR / "all_model_metrics.csv")
    print(CSV_OUTPUT_DIR / "xgb_search_results.csv")
    print(CSV_OUTPUT_DIR / "mlp_search_results.csv")
    print(CSV_OUTPUT_DIR / "xgb_gridsearchcv_results.csv")
    print(CSV_OUTPUT_DIR / "mlp_gridsearchcv_results.csv")
    print(CSV_OUTPUT_DIR / "xgb_cross_val_scores.csv")
    print(CSV_OUTPUT_DIR / "mlp_cross_val_scores.csv")
    print(CSV_OUTPUT_DIR / "xgb_learning_curve.csv")
    print(CSV_OUTPUT_DIR / "mlp_learning_curve.csv")
    print(CSV_OUTPUT_DIR / "mlp_validation_curve.csv")
    print(CSV_OUTPUT_DIR / "xgb_training_curve.csv")
    print(CSV_OUTPUT_DIR / "mlp_loss_curve.csv")
    print(CSV_OUTPUT_DIR / "xgb_feature_importance.csv")


if __name__ == "__main__":
    main()
