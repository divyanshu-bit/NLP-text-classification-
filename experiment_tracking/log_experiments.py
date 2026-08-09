"""
Logs this project's actual, already-documented model results into MLflow
as real experiment runs.

This is NOT a re-run of the models - it's a record of the real numbers
already produced in Weeks 3, 4, and 5 (see PROJECT_TRACKER.md), organized
the way MLflow expects: one run per model/version, with its parameters
and metrics attached, so they can all be browsed and compared later in
the MLflow UI instead of only living in a markdown table.

Run this once to populate the tracking store:
    python log_experiments.py

Then view the results:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
    (opens a dashboard at http://127.0.0.1:5000)
"""

import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")


def log_run(experiment_name, run_name, params, metrics, tags=None):
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if tags:
            mlflow.set_tags(tags)


# ---------------------------------------------------------------------------
# Week 3 — Classical ML models
# ---------------------------------------------------------------------------
EXP_WEEK3 = "Week3_Classical_ML"

log_run(
    EXP_WEEK3, "naive_bayes",
    params={"model_type": "MultinomialNB", "vectorizer": "TF-IDF (5000 features)"},
    metrics={"val_accuracy": 0.93, "val_macro_f1": 0.93},
    tags={"week": "3", "status": "baseline"},
)

log_run(
    EXP_WEEK3, "logistic_regression",
    params={"model_type": "LogisticRegression", "max_iter": 1000, "vectorizer": "TF-IDF (5000 features)"},
    metrics={"val_accuracy": 0.94, "val_macro_f1": 0.94},
    tags={"week": "3"},
)

log_run(
    EXP_WEEK3, "svm_linear_selected",
    params={
        "model_type": "LinearSVC", "C": 1, "kernel": "linear",
        "vectorizer": "TF-IDF (5000 features)",
        "tuning": "GridSearchCV (C: [0.1, 1, 10])", "cv_folds": 5,
    },
    metrics={
        "val_accuracy": 0.95, "val_macro_f1": 0.95,
        "cv_f1_macro_mean": 0.948, "cv_f1_macro_std": 0.0035,
        "roc_auc_macro_ovr": 0.989,
        "test_accuracy": 0.96, "test_macro_f1": 0.96,
    },
    tags={"week": "3", "status": "production_model", "selected": "true"},
)

log_run(
    EXP_WEEK3, "random_forest",
    params={"model_type": "RandomForestClassifier", "params": "default", "vectorizer": "TF-IDF (5000 features)"},
    metrics={"val_accuracy": 0.92, "val_macro_f1": 0.92},
    tags={"week": "3"},
)

# ---------------------------------------------------------------------------
# Week 4 — Deep learning (Word2Vec + LSTM / CNN)
# ---------------------------------------------------------------------------
EXP_WEEK4 = "Week4_Deep_Learning"

log_run(
    EXP_WEEK4, "lstm_v1_frozen_embeddings",
    params={"model_type": "LSTM", "embeddings_trainable": False, "max_len": 100},
    metrics={"val_accuracy": 0.87},
    tags={"week": "4", "note": "frozen embeddings bottleneck confirmed"},
)

log_run(
    EXP_WEEK4, "lstm_v2_trainable",
    params={"model_type": "LSTM", "embeddings_trainable": True, "early_stopping": False},
    metrics={"val_accuracy": 0.937},
    tags={"week": "4"},
)

log_run(
    EXP_WEEK4, "lstm_v3_early_stop_patience3",
    params={"model_type": "LSTM", "early_stopping_patience": 3},
    metrics={"val_accuracy": 0.844},
    tags={"week": "4", "note": "stopped too early during unstable training"},
)

log_run(
    EXP_WEEK4, "lstm_v4_patience6",
    params={"model_type": "LSTM", "early_stopping_patience": 6},
    metrics={"val_accuracy": 0.9506, "train_accuracy": 0.992, "train_val_gap": 0.041},
    tags={"week": "4", "note": "overfit - larger gap, not selected"},
)

log_run(
    EXP_WEEK4, "lstm_v5_final_selected",
    params={
        "model_type": "LSTM", "recurrent_dropout": 0.2, "dropout": 0.5,
        "early_stopping_patience": 6,
    },
    metrics={
        "val_accuracy": 0.9458, "train_val_gap": 0.013,
        "test_accuracy": 0.95, "test_macro_f1": 0.95,
    },
    tags={"week": "4", "status": "selected_lstm", "selected": "true"},
)

log_run(
    EXP_WEEK4, "cnn_v1",
    params={"model_type": "CNN", "conv_filters": 128, "kernel_size": 5, "dropout": 0.5},
    metrics={"val_accuracy": 0.953, "train_accuracy": 0.995, "train_val_gap": 0.042},
    tags={"week": "4", "note": "overfit - larger gap, not selected"},
)

log_run(
    EXP_WEEK4, "cnn_v2_final_selected",
    params={
        "model_type": "CNN", "conv_filters": 128, "kernel_size": 5,
        "spatial_dropout": 0.3, "l2_regularization": 0.001,
    },
    metrics={
        "val_accuracy": 0.9506, "train_val_gap": 0.025,
        "test_accuracy": 0.95, "test_macro_f1": 0.95,
    },
    tags={"week": "4", "status": "selected_cnn", "selected": "true"},
)

# ---------------------------------------------------------------------------
# Week 5 — BERT fine-tuning
# ---------------------------------------------------------------------------
EXP_WEEK5 = "Week5_BERT_Finetuning"

log_run(
    EXP_WEEK5, "bert_attempt1_baseline",
    params={
        "model_type": "bert-base-uncased", "epochs": 3, "learning_rate": 2e-5,
        "batch_size": 16, "weight_decay": 0,
    },
    metrics={
        "final_train_loss": 0.0843, "val_accuracy": 0.9564, "val_macro_f1": 0.9558,
        "train_accuracy": 0.9879, "train_val_gap": 0.0286,
    },
    tags={"week": "5"},
)

log_run(
    EXP_WEEK5, "bert_attempt2_weight_decay",
    params={
        "model_type": "bert-base-uncased", "epochs": 2, "learning_rate": 2e-5,
        "batch_size": 16, "weight_decay": 0.01,
    },
    metrics={
        "final_train_loss": 0.126, "val_accuracy": 0.9554, "val_macro_f1": 0.9548,
        "train_val_gap": 0.0276,
    },
    tags={"week": "5", "note": "regularization test - gap barely moved, abandoned"},
)

log_run(
    EXP_WEEK5, "bert_attempt3_final_selected",
    params={
        "model_type": "bert-base-uncased", "epochs": 3, "learning_rate": 2e-5,
        "batch_size": 16, "weight_decay": 0,
    },
    metrics={
        "final_train_loss": 0.0823, "val_accuracy": 0.9564,
        "test_accuracy": 0.9616, "test_macro_f1": 0.9614,
        "model_size_mb": 418.36, "cpu_latency_ms": 120.745,
    },
    tags={"week": "5", "status": "best_overall_score", "selected": "true"},
)

# ---------------------------------------------------------------------------
# Week 6 — Deployment decision comparison (SVM vs BERT, side by side)
# ---------------------------------------------------------------------------
EXP_WEEK6 = "Week6_Deployment_Decision"

log_run(
    EXP_WEEK6, "svm_deployed",
    params={"model_type": "LinearSVC (probability-enabled)", "deployed": True},
    metrics={
        "test_accuracy": 0.96, "test_macro_f1": 0.96,
        "model_size_mb": 0.33, "cpu_latency_ms": 0.198,
    },
    tags={"week": "6", "status": "PRODUCTION_MODEL", "selected": "true"},
)

log_run(
    EXP_WEEK6, "bert_not_deployed",
    params={"model_type": "bert-base-uncased", "deployed": False},
    metrics={
        "test_accuracy": 0.9616, "test_macro_f1": 0.9614,
        "model_size_mb": 418.36, "cpu_latency_ms": 120.745,
    },
    tags={"week": "6", "status": "best_score_not_deployed",
          "reason": "1268x larger, 610x slower for 0.0016 accuracy gain"},
)

print("All experiment runs logged successfully.")
print("Run 'mlflow ui --backend-store-uri sqlite:///mlflow.db' in this folder, then open http://127.0.0.1:5000 to view them.")
