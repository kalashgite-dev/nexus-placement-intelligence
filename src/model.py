"""Training, evaluation, persistence and inference for the NEXUS model."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    ARTIFACT_DIR,
    CATEGORICAL_FEATURES,
    DB_PATH,
    FEATURE_LABELS,
    FEATURE_MAX,
    FEATURES,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    MODEL_VERSION,
    NUMERIC_FEATURES,
    RANDOM_STATE,
)
from .database import init_database, load_students

_BUNDLE_CACHE: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Preprocessing + candidate models
# ---------------------------------------------------------------------------

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def _classifier_candidates() -> dict[str, Any]:
    return {
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=260,
            learning_rate=0.055,
            max_depth=5,
            min_samples_leaf=24,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=14,
            min_samples_leaf=4,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=3000,
            random_state=RANDOM_STATE,
        ),
    }


def _salary_regressor() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=350,
        max_depth=12,
        min_samples_leaf=5,
        max_features=0.7,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def _classifier_pipeline(estimator: Any) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])


def _salary_pipeline() -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", _salary_regressor())])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _round_list(values: np.ndarray, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def train_and_save(verbose: bool = True) -> dict[str, Any]:
    """Train candidate models, evaluate on a holdout set, and save artifacts."""
    global _BUNDLE_CACHE

    init_database(force=False)
    df = load_students()
    X = df[FEATURES]
    y = df["placed"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    holdout_probs: dict[str, np.ndarray] = {}

    for name, estimator in _classifier_candidates().items():
        started = time.perf_counter()
        pipeline = _classifier_pipeline(estimator)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started

        probs = pipeline.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        fitted_pipelines[name] = pipeline
        holdout_probs[name] = probs
        candidates.append(
            {
                "name": name,
                "cv_auc_mean": round(float(cv_scores.mean()), 4),
                "cv_auc_std": round(float(cv_scores.std()), 4),
                "test_auc": round(float(roc_auc_score(y_test, probs)), 4),
                "test_f1": round(float(f1_score(y_test, preds)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "fit_seconds": round(float(fit_seconds), 1),
            }
        )
        if verbose:
            print(
                f"[model] {name:<20} CV AUC {cv_scores.mean():.4f} +/- {cv_scores.std():.4f} "
                f"| test AUC {roc_auc_score(y_test, probs):.4f} | {fit_seconds:.1f}s"
            )

    # Select by cross-validated ROC-AUC; the holdout set stays untouched for selection.
    best_name = max(candidates, key=lambda item: item["cv_auc_mean"])["name"]
    best_estimator = _classifier_candidates()[best_name]
    best_train_pipeline = fitted_pipelines[best_name]
    best_probs = holdout_probs[best_name]
    best_preds = (best_probs >= 0.5).astype(int)

    # Final classifier is refit on the full cohort for deployment.
    final_classifier = _classifier_pipeline(clone(best_estimator))
    final_classifier.fit(X, y)

    tn, fp, fn, tp = confusion_matrix(y_test, best_preds, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y_test, best_probs)

    # Salary model: trained only on placed students (salary exists only for them).
    placed_df = df[df["placed"] == 1].copy()
    sal_train, sal_test = train_test_split(
        placed_df, test_size=0.20, random_state=RANDOM_STATE
    )
    salary_model_eval = _salary_pipeline()
    salary_model_eval.fit(sal_train[FEATURES], sal_train["salary_lpa"])
    sal_preds = salary_model_eval.predict(sal_test[FEATURES])
    sal_mae = float(mean_absolute_error(sal_test["salary_lpa"], sal_preds))
    sal_rmse = float(np.sqrt(np.mean((sal_test["salary_lpa"] - sal_preds) ** 2)))
    sal_r2 = float(1.0 - np.sum((sal_test["salary_lpa"] - sal_preds) ** 2) / np.sum(
        (sal_test["salary_lpa"] - sal_test["salary_lpa"].mean()) ** 2
    ))

    final_regressor = _salary_pipeline()
    final_regressor.fit(placed_df[FEATURES], placed_df["salary_lpa"])

    # Model-agnostic feature importance on the holdout set.
    perm = permutation_importance(
        best_train_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    raw_importance = np.clip(perm.importances_mean, 0.0, None)
    total_importance = float(raw_importance.sum()) or 1.0
    importance_items = sorted(
        [
            {
                "feature": feature,
                "label": FEATURE_LABELS[feature],
                "importance": round(float(raw_importance[i]) / total_importance, 4),
                "raw_auc_drop": round(float(perm.importances_mean[i]), 4),
            }
            for i, feature in enumerate(FEATURES)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    # Reference ("typical student") profile used for prediction drivers.
    reference: dict[str, Any] = {}
    for feature in NUMERIC_FEATURES:
        value = float(df[feature].median())
        reference[feature] = round(value, 1) if feature == "cgpa" else int(round(value))
    reference["branch"] = str(df["branch"].mode().iloc[0])

    placed_mask = df["placed"] == 1
    dataset_summary = {
        "total_students": int(len(df)),
        "placed_students": int(placed_mask.sum()),
        "placement_rate": round(float(df["placed"].mean()), 4),
        "avg_package_lpa": round(float(df.loc[placed_mask, "salary_lpa"].mean()), 2),
        "median_package_lpa": round(float(df.loc[placed_mask, "salary_lpa"].median()), 2),
        "highest_package_lpa": round(float(df.loc[placed_mask, "salary_lpa"].max()), 1),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "features": len(FEATURES),
        "cohort": "2026",
    }

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, best_preds)), 4),
        "precision": round(float(precision_score(y_test, best_preds)), 4),
        "recall": round(float(recall_score(y_test, best_preds)), 4),
        "f1": round(float(f1_score(y_test, best_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, best_probs)), 4),
        "log_loss": round(float(log_loss(y_test, best_probs)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    salary_metrics = {
        "cv_r2_mean": round(float(sal_r2), 4),
        "mae_lpa": round(sal_mae, 3),
        "rmse_lpa": round(sal_rmse, 3),
        "test_rows": int(len(sal_test)),
    }

    metrics: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "selected_model": best_name,
        "selection_rule": "Highest 5-fold cross-validated ROC-AUC on the training split",
        "threshold": 0.5,
        "dataset": dataset_summary,
        "test": test_metrics,
        "salary": salary_metrics,
        "candidates": sorted(candidates, key=lambda item: item["cv_auc_mean"], reverse=True),
        "roc_curve": {"fpr": _round_list(fpr), "tpr": _round_list(tpr)},
        "holdout": {
            "y_true": [int(v) for v in y_test.tolist()],
            "y_prob": _round_list(best_probs, 5),
        },
        "feature_importance": importance_items,
        "reference": reference,
    }

    bundle = {
        "version": MODEL_VERSION,
        "trained_at": metrics["trained_at"],
        "threshold": 0.5,
        "selected_model": best_name,
        "features": FEATURES,
        "classifier": final_classifier,
        "regressor": final_regressor,
        "reference": reference,
        "metrics": metrics,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _BUNDLE_CACHE = bundle

    if verbose:
        print(
            f"[model] Selected {best_name} | holdout ROC-AUC {test_metrics['roc_auc']:.4f} "
            f"| F1 {test_metrics['f1']:.4f} | accuracy {test_metrics['accuracy']:.4f}"
        )
        print(
            f"[model] Salary model R2 {salary_metrics['cv_r2_mean']:.3f} | "
            f"MAE {salary_metrics['mae_lpa']:.2f} LPA"
        )
        print(f"[model] Saved bundle to {MODEL_PATH}")

    return bundle


def ensure_ready() -> None:
    """Make sure the database, model bundle and metrics exist."""
    init_database(force=False)
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        if not DB_PATH.exists():
            init_database(force=True)
        train_and_save(verbose=False)


def load_bundle(force_reload: bool = False) -> dict[str, Any]:
    global _BUNDLE_CACHE
    if _BUNDLE_CACHE is None or force_reload:
        ensure_ready()
        _BUNDLE_CACHE = joblib.load(MODEL_PATH)
    return _BUNDLE_CACHE


def load_metrics(bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if bundle is not None:
        return bundle["metrics"]
    return load_bundle()["metrics"]


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _frame(inputs: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{feature: inputs[feature] for feature in FEATURES}])


def probability_for(inputs: dict[str, Any], bundle: dict[str, Any]) -> float:
    return float(bundle["classifier"].predict_proba(_frame(inputs))[0, 1])


def _band(probability: float) -> dict[str, str]:
    if probability >= 0.70:
        return {
            "key": "strong",
            "label": "Strong momentum",
            "tone": "On track",
            "color": "#b8f26b",
            "range": "70–100%",
        }
    if probability >= 0.45:
        return {
            "key": "moderate",
            "label": "Building momentum",
            "tone": "Keep pushing",
            "color": "#ffc56b",
            "range": "45–70%",
        }
    return {
        "key": "risk",
        "label": "At risk",
        "tone": "Act now",
        "color": "#ff7292",
        "range": "0–45%",
    }


def _drivers(inputs: dict[str, Any], current_probability: float, bundle: dict[str, Any]) -> dict[str, list[dict]]:
    """Counterfactual drivers: effect of each feature vs a typical student."""
    reference = bundle["reference"]
    items: list[dict] = []
    for feature in FEATURES:
        current_value = inputs[feature]
        reference_value = reference[feature]
        if feature == "branch" and current_value == reference_value:
            continue
        alt = dict(inputs)
        alt[feature] = reference_value
        alt_probability = probability_for(alt, bundle)
        delta = current_probability - alt_probability
        items.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS[feature],
                "current": current_value,
                "reference": reference_value,
                "delta": delta,
            }
        )
    positive = sorted([item for item in items if item["delta"] > 0], key=lambda x: x["delta"], reverse=True)
    negative = sorted([item for item in items if item["delta"] < 0], key=lambda x: x["delta"])
    return {"positive": positive, "negative": negative}


def _format_value(feature: str, value: Any) -> str:
    if feature == "cgpa":
        return f"{float(value):.2f}"
    if feature in ("branch",):
        return str(value)
    return f"{int(round(float(value)))}"


def _actions(inputs: dict[str, Any], current_probability: float, bundle: dict[str, Any]) -> list[dict]:
    options = [
        ("aptitude_score", 6, "Aptitude sprint", "Practice quantitative and logical reasoning sets weekly."),
        ("technical_score", 6, "Deepen technical skills", "Finish one guided skill track and a mini-project."),
        ("coding_score", 6, "Sharpen coding", "Solve 3–4 data structures and algorithms problems each week."),
        ("communication_score", 6, "Strengthen communication", "Join mock group discussions and presentation drills."),
        ("mock_interviews", 1, "Add a mock interview", "Practice structured answers and collect feedback."),
        ("internships_count", 1, "Add an internship", "Target a 6–8 week project-based internship."),
        ("projects_count", 1, "Ship another project", "Build and deploy one portfolio-ready project."),
        ("certifications_count", 1, "Earn a certification", "Choose one role-relevant credential and finish it."),
        ("hackathons_count", 1, "Join a hackathon", "Build a team prototype under a tight deadline."),
        ("backlogs", -1, "Clear one backlog", "Prioritise the subject and clear it this semester."),
        ("cgpa", 0.4, "Lift your CGPA", "Focus on high-credit courses next semester."),
    ]
    actions: list[dict] = []
    for feature, step, title, detail in options:
        current_value = inputs[feature]
        if feature == "backlogs":
            if current_value <= 0:
                continue
            new_value = max(0, current_value - 1)
            label = "Clear one active backlog" if current_value == 1 else "Clear one active backlog"
        else:
            maximum = FEATURE_MAX[feature]
            new_value = min(maximum, current_value + step)
            if feature == "cgpa":
                new_value = round(min(maximum, current_value + 0.4), 2)
            else:
                new_value = int(round(new_value))
            if new_value <= current_value:
                continue
            label = title
        alt = dict(inputs)
        alt[feature] = new_value
        delta = probability_for(alt, bundle) - current_probability
        if delta <= 0.002:
            continue
        if feature == "backlogs":
            change = f"Clear 1 backlog → {int(new_value)} remaining"
        elif feature == "cgpa":
            change = f"CGPA {float(current_value):.2f} → {float(new_value):.2f}"
        else:
            change = f"{FEATURE_LABELS[feature]} {_format_value(feature, current_value)} → {_format_value(feature, new_value)}"
        actions.append(
            {
                "feature": feature,
                "title": label,
                "change": change,
                "detail": detail,
                "lift": delta,
                "lift_pts": round(delta * 100, 1),
            }
        )
    return sorted(actions, key=lambda item: item["lift"], reverse=True)


def recommend_track(inputs: dict[str, Any]) -> str:
    """Transparent heuristic that maps strengths to a likely hiring track."""
    branch = inputs["branch"]
    coding = inputs["coding_score"]
    technical = inputs["technical_score"]
    aptitude = inputs["aptitude_score"]
    communication = inputs["communication_score"]
    projects = inputs["projects_count"]

    if coding >= 72 and technical >= 68:
        return "Software Engineer"
    if technical >= 72 and aptitude >= 68 and coding >= 58:
        return "Data / ML Analyst"
    if branch in ("ECE", "EEE") and technical >= 65:
        return "Core / Embedded Engineer"
    if branch in ("MECH", "CIVIL"):
        return "Graduate Engineer Trainee"
    if communication >= 72 and aptitude >= 62:
        return "Business Analyst"
    if technical >= 65 and projects >= 2:
        return "Associate Software Engineer"
    return "Graduate Trainee"


def predict_student(inputs: dict[str, Any], bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score one student and return probability, salary, drivers and actions."""
    if bundle is None:
        bundle = load_bundle()
    clean = {feature: inputs[feature] for feature in FEATURES}
    clean["branch"] = str(clean["branch"])
    clean["cgpa"] = round(float(clean["cgpa"]), 2)
    for key in NUMERIC_FEATURES:
        if key != "cgpa":
            clean[key] = int(clean[key])

    probability = probability_for(clean, bundle)
    threshold = float(bundle.get("threshold", 0.5))
    predicted_placed = int(probability >= threshold)
    band = _band(probability)

    salary = float(bundle["regressor"].predict(_frame(clean))[0])
    salary = float(np.clip(salary, 3.2, 38.0))
    mae = float(bundle["metrics"]["salary"]["mae_lpa"])
    margin = max(0.4, 1.15 * mae)
    salary_low = max(3.0, salary - margin)
    salary_high = min(45.0, salary + margin)

    drivers = _drivers(clean, probability, bundle)
    actions = _actions(clean, probability, bundle)

    return {
        "inputs": clean,
        "probability": probability,
        "probability_pct": round(probability * 100, 1),
        "predicted_placed": predicted_placed,
        "outcome_label": "Likely placed" if predicted_placed else "At risk of not being placed",
        "band": band,
        "salary_lpa": round(salary, 1),
        "salary_low_lpa": round(salary_low, 1),
        "salary_high_lpa": round(salary_high, 1),
        "drivers": drivers,
        "actions": actions[:3],
        "track": recommend_track(clean),
        "threshold": threshold,
        "model_version": bundle["version"],
        "selected_model": bundle["selected_model"],
    }


def classification_at_threshold(y_true: list[int], y_prob: list[float], threshold: float) -> dict[str, Any]:
    """Recompute holdout metrics for a chosen decision threshold."""
    yt = np.asarray(y_true, dtype=int)
    yp = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "predicted_placed": int(yp.sum()),
    }
