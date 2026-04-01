from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


CSV_OUTPUT_DIR = Path("output_csv")
PLOT_OUTPUT_DIR = Path("output_plots")


# --------------------------------------------------
# Data Loading Helpers And Validation
# --------------------------------------------------


def load_csv(path):
    # Load one saved CSV artifact from disk.
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV file: {path}")
    return pd.read_csv(path)


def require_metric_columns(results_df, model_name):
    # Check that the search results contain the columns needed for averaged comparisons.
    required_columns = ["accuracy", "precision", "recall", "f1", "auc_pr", "training_time_sec"]
    missing_columns = [column for column in required_columns if column not in results_df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(
            f"{model_name} search results are missing required columns: {missing_text}. "
            "Please rerun `python train_models.py` to regenerate the output CSV files."
        )


# --------------------------------------------------
# Plotting And Evaluation Section
# --------------------------------------------------


def save_plot_training_curve(curve_df, output_dir):
    # Plot XGBoost training and validation loss from the saved curve CSV.
    plt.figure(figsize=(8, 5))
    plt.plot(curve_df["round"], curve_df["train_logloss"], label="Train log loss")
    plt.plot(curve_df["round"], curve_df["val_logloss"], label="Validation log loss")
    plt.xlabel("Boosting round")
    plt.ylabel("Log loss")
    plt.title("XGBoost Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "xgb_validation_curve.png", dpi=200)
    plt.close()


def save_plot_feature_importance(importance_df, output_dir):
    # Plot the top XGBoost features from the saved importance CSV.
    top_importance = importance_df.head(20).sort_values(by="importance", ascending=True)
    plt.figure(figsize=(9, 7))
    plt.barh(top_importance["feature"], top_importance["importance"])
    plt.xlabel("Importance")
    plt.title("Top 20 XGBoost Feature Importances")
    plt.tight_layout()
    plt.savefig(output_dir / "xgb_feature_importance.png", dpi=200)
    plt.close()


def save_plot_xgb_learning_rates(results_df, output_dir):
    # Plot the average validation AUC-PR achieved for each XGBoost learning rate.
    learning_rate_summary = results_df.groupby("learning_rate", as_index=False)["auc_pr"].mean()
    learning_rate_summary = learning_rate_summary.sort_values(by="learning_rate")
    learning_rate_summary.to_csv(CSV_OUTPUT_DIR / "xgb_learning_rate_results.csv", index=False)

    plt.figure(figsize=(7, 5))
    labels = learning_rate_summary["learning_rate"].astype(str)
    plt.bar(labels, learning_rate_summary["auc_pr"])
    plt.xlabel("Learning rate")
    plt.ylabel("Average validation AUC-PR")
    plt.title("XGBoost Learning Rate Average Validation AUC-PR")
    plt.tight_layout()
    plt.savefig(output_dir / "xgb_learning_rate_comparison.png", dpi=200)
    plt.close()


def save_plot_mlp_loss(loss_df, output_dir):
    # Plot the MLP training loss curve from the saved loss CSV.
    plt.figure(figsize=(8, 5))
    plt.plot(loss_df["iteration"], loss_df["training_loss"])
    plt.xlabel("Iteration")
    plt.ylabel("Training loss")
    plt.title("MLP Training Loss Curve")
    plt.tight_layout()
    plt.savefig(output_dir / "mlp_loss_curve.png", dpi=200)
    plt.close()


def save_plot_mlp_architectures(results_df, output_dir):
    # Plot average validation performance across the tested MLP architectures.
    architecture_scores = results_df.copy()
    architecture_scores["architecture"] = architecture_scores["hidden_layer_sizes"].astype(str)
    average_by_architecture = architecture_scores.groupby("architecture", as_index=False)["auc_pr"].mean()
    average_by_architecture = average_by_architecture.sort_values(by="auc_pr", ascending=False)
    average_by_architecture.to_csv(CSV_OUTPUT_DIR / "mlp_architecture_average_auc_pr.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.bar(average_by_architecture["architecture"], average_by_architecture["auc_pr"])
    plt.xlabel("Hidden layer sizes")
    plt.ylabel("Average validation AUC-PR")
    plt.title("MLP Architecture Average Validation AUC-PR")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_dir / "mlp_architecture_comparison.png", dpi=200)
    plt.close()


def save_time_comparison_plot(xgb_results, mlp_results, output_dir):
    # Plot mean training time with min and max bounds for each model family.
    summary = pd.DataFrame(
        [
            {
                "model": "GBDT (XGBoost)",
                "mean": xgb_results["training_time_sec"].mean(),
                "min": xgb_results["training_time_sec"].min(),
                "max": xgb_results["training_time_sec"].max(),
            },
            {
                "model": "MLP",
                "mean": mlp_results["training_time_sec"].mean(),
                "min": mlp_results["training_time_sec"].min(),
                "max": mlp_results["training_time_sec"].max(),
            },
        ]
    )
    summary["lower_error"] = summary["mean"] - summary["min"]
    summary["upper_error"] = summary["max"] - summary["mean"]
    summary.to_csv(CSV_OUTPUT_DIR / "training_time_summary.csv", index=False)

    plt.figure(figsize=(8, 5))
    positions = [0.0, 0.09]
    plt.errorbar(
        positions,
        summary["mean"],
        yerr=[summary["lower_error"], summary["upper_error"]],
        fmt="o",
        capsize=8,
        elinewidth=2,
    )
    plt.xticks(positions, summary["model"])
    plt.xlim(-0.035, 0.125)
    plt.ylabel("Training time (seconds)")
    plt.title("Training Time Mean With Min-Max Range")
    plt.tight_layout()
    plt.savefig(output_dir / "training_time_comparison.png", dpi=200)
    plt.close()


def save_final_comparison_table(xgb_results, mlp_results, output_dir):
    # Save the average side-by-side comparison table across all tested settings.
    comparison = pd.DataFrame(
        [
            {
                "model": "GBDT (XGBoost)",
                "accuracy": xgb_results["accuracy"].mean(),
                "precision": xgb_results["precision"].mean(),
                "recall": xgb_results["recall"].mean(),
                "f1": xgb_results["f1"].mean(),
                "auc_pr": xgb_results["auc_pr"].mean(),
                "training_time_sec": xgb_results["training_time_sec"].mean(),
            },
            {
                "model": "MLP",
                "accuracy": mlp_results["accuracy"].mean(),
                "precision": mlp_results["precision"].mean(),
                "recall": mlp_results["recall"].mean(),
                "f1": mlp_results["f1"].mean(),
                "auc_pr": mlp_results["auc_pr"].mean(),
                "training_time_sec": mlp_results["training_time_sec"].mean(),
            },
        ]
    )
    comparison.to_csv(output_dir / "comparison_table.csv", index=False)
    comparison.to_csv(output_dir / "metrics_summary.csv", index=False)
    return comparison


# --------------------------------------------------
# Main Runner
# --------------------------------------------------


def main():
    # Read saved training artifacts and generate all plots and comparison tables.
    PLOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("---------------- Loading Saved Outputs ----------------")
    xgb_results = load_csv(CSV_OUTPUT_DIR / "xgb_search_results.csv")
    mlp_results = load_csv(CSV_OUTPUT_DIR / "mlp_search_results.csv")
    xgb_curve = load_csv(CSV_OUTPUT_DIR / "xgb_training_curve.csv")
    mlp_curve = load_csv(CSV_OUTPUT_DIR / "mlp_loss_curve.csv")
    xgb_importance = load_csv(CSV_OUTPUT_DIR / "xgb_feature_importance.csv")
    require_metric_columns(xgb_results, "XGBoost")
    require_metric_columns(mlp_results, "MLP")

    print("\n---------------- Generating Plots ----------------")
    save_plot_training_curve(xgb_curve, PLOT_OUTPUT_DIR)
    save_plot_feature_importance(xgb_importance, PLOT_OUTPUT_DIR)
    save_plot_xgb_learning_rates(xgb_results, PLOT_OUTPUT_DIR)
    save_plot_mlp_loss(mlp_curve, PLOT_OUTPUT_DIR)
    save_plot_mlp_architectures(mlp_results, PLOT_OUTPUT_DIR)
    save_time_comparison_plot(xgb_results, mlp_results, PLOT_OUTPUT_DIR)

    print("\n---------------- Final Evaluation ----------------")
    comparison = save_final_comparison_table(xgb_results, mlp_results, CSV_OUTPUT_DIR)
    print(comparison.to_string(index=False))

    print("\nSaved evaluation files:")
    print(CSV_OUTPUT_DIR / "comparison_table.csv")
    print(CSV_OUTPUT_DIR / "metrics_summary.csv")
    print(CSV_OUTPUT_DIR / "xgb_learning_rate_results.csv")
    print(CSV_OUTPUT_DIR / "training_time_summary.csv")
    print(PLOT_OUTPUT_DIR / "xgb_validation_curve.png")
    print(PLOT_OUTPUT_DIR / "xgb_feature_importance.png")
    print(PLOT_OUTPUT_DIR / "xgb_learning_rate_comparison.png")
    print(PLOT_OUTPUT_DIR / "mlp_loss_curve.png")
    print(PLOT_OUTPUT_DIR / "mlp_architecture_comparison.png")
    print(PLOT_OUTPUT_DIR / "training_time_comparison.png")


if __name__ == "__main__":
    main()
