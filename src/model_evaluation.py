"""Step 4: compare the 15 experiments, save the best model and use it.

Rule: the highest Macro F1 wins, because it treats all categories equally.
If two experiments have the same Macro F1, the higher accuracy wins.

Run from the project folder:  python src/model_evaluation.py
"""
import json
import shutil

import joblib
import matplotlib

matplotlib.use("Agg")  # save charts as files, without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, log_loss,
                             precision_recall_fscore_support)
from sklearn.model_selection import cross_val_predict

from feature_extraction import TFIDF_CONFIG, extract_keywords
from model_training import (MODELS_DIR, PREDICTIONS_DIR, RANDOM_STATE, TEST_SIZE, VECTORIZERS_DIR,
                            create_models, experiment_name, split_data)
from preprocessing import APPROACHES, PROCESSED_DATA, REPORTS_DIR, TARGET, preprocess

BEST_MODEL = MODELS_DIR / "best_model.joblib"
BEST_VECTORIZER = VECTORIZERS_DIR / "best_vectorizer.joblib"
METADATA = MODELS_DIR / "model_metadata.json"


# ----- Evaluate and compare -----

def calculate_metrics(actual, predicted):
    """Compare the predictions with the correct labels."""
    # macro: every category counts the same. weighted: bigger categories count more.
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        actual, predicted, average="macro", zero_division=0)
    weighted_f1 = precision_recall_fscore_support(
        actual, predicted, average="weighted", zero_division=0)[2]
    return {"accuracy": accuracy_score(actual, predicted), "macro_precision": precision,
            "macro_recall": recall, "macro_f1": macro_f1, "weighted_f1": weighted_f1}


def save_reports(actual, predicted, name):
    """Save the classification report and the confusion matrix of one experiment."""
    (REPORTS_DIR / "classification_reports").mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "confusion_matrices").mkdir(parents=True, exist_ok=True)

    report = classification_report(actual, predicted, digits=4, zero_division=0)
    (REPORTS_DIR / "classification_reports" / f"{name}.txt").write_text(report, encoding="utf-8")

    # Rows are the correct categories and columns are the predicted categories
    figure, axes = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(actual, predicted, ax=axes, cmap="Greens", xticks_rotation=45)
    axes.set_title(name)
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "confusion_matrices" / f"{name}.png", dpi=120)
    plt.close(figure)


def rank_experiments(results):
    """Sort by Macro F1, then accuracy. The best experiment comes first."""
    ranked = pd.DataFrame(results).sort_values(["macro_f1", "accuracy"], ascending=False)
    ranked["rank"] = range(1, len(ranked) + 1)
    ranked["is_best"] = ranked["rank"] == 1
    return ranked.reset_index(drop=True)


def save_chart(ranked):
    """Draw the Macro F1 of all experiments."""
    table = ranked.pivot(index="model", columns="text_version", values="macro_f1")
    table = table.sort_values("letters_only", ascending=False)
    axes = table.plot.bar(figsize=(11, 5), rot=0, width=0.8, color=["#94a3b8", "#0d9488", "#0b1f3a"])
    for bars in axes.containers:
        axes.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    axes.set(title="Macro F1 of all experiments", xlabel="", ylabel="Macro F1 (test set)", ylim=(0, 1))
    axes.legend(title="Preprocessing", loc="lower right")
    axes.figure.tight_layout()
    axes.figure.savefig(REPORTS_DIR / "model_comparison.png", dpi=150)
    plt.close(axes.figure)


def find_confidence_scale(model, vectorizer, approach):
    """Find the number that turns SVM scores into realistic percentages.

    Only training papers are used. The predicted categories do not change.
    """
    train, _ = split_data(pd.read_csv(PROCESSED_DATA, keep_default_na=False))
    features = vectorizer.transform(train[approach])
    # Score every paper with a model that was not trained on that paper
    scores = cross_val_predict(clone(model), features, train[TARGET], cv=5, method="decision_function")
    # Choose the scale whose percentages fit the correct labels best
    result = minimize_scalar(lambda scale: log_loss(train[TARGET], softmax(scale * scores, axis=1)),
                             bounds=(0.1, 20), method="bounded")
    return round(float(result.x), 4)


def save_best_model(best):
    """Copy the best model and the vectorizer of the same experiment, and describe them."""
    approach, model_name = best["text_version"], best["model"]
    shutil.copy2(MODELS_DIR / f"{experiment_name(approach, model_name)}.joblib", BEST_MODEL)
    shutil.copy2(VECTORIZERS_DIR / f"{approach}.joblib", BEST_VECTORIZER)

    model = joblib.load(BEST_MODEL)
    scale = None  # models with predict_proba do not need it
    if not hasattr(model, "predict_proba"):
        scale = find_confidence_scale(model, joblib.load(BEST_VECTORIZER), approach)
    metric_names = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    metadata = {
        "best_model_name": model_name,
        "preprocessing_version": approach,
        "preprocessing_label": approach.replace("_", " ").title(),
        "selection_metric": "macro_f1 (tie: accuracy)",
        **{name: round(float(best[name]), 4) for name in metric_names},
        "n_train_samples": int(best["n_train"]),
        "n_test_samples": int(best["n_test"]),
        "categories": [str(label) for label in model.classes_],
        "supports_probabilities": True,
        "confidence_scale": scale,
        "tfidf_config": TFIDF_CONFIG,
        "model_params": {key: value for key, value in model.get_params().items() if value != "deprecated"},
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE, "stratify": True},
    }
    METADATA.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    results = []
    for approach in APPROACHES:
        for model_name in create_models():
            name = experiment_name(approach, model_name)
            path = PREDICTIONS_DIR / f"{name}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing {path.name}. Run model_training.py first.")

            data = pd.read_csv(path)
            save_reports(data["actual"], data["predicted"], name)
            n_test = len(data)
            results.append({"model": model_name, "text_version": approach,
                            **calculate_metrics(data["actual"], data["predicted"]),
                            "n_train": round(n_test / TEST_SIZE) - n_test, "n_test": n_test})

    ranked = rank_experiments(results)
    ranked.round(4).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    save_chart(ranked)
    save_best_model(ranked.iloc[0])

    print(ranked[["rank", "model", "text_version", "accuracy", "macro_f1"]].round(4).to_string(index=False))
    print(f"\nBest: {ranked.at[0, 'model']} on {ranked.at[0, 'text_version']}")


# ----- Use the best model for a new paper -----

def load_best_model():
    """Load the best model, its vectorizer and its description."""
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    return joblib.load(BEST_MODEL), joblib.load(BEST_VECTORIZER), metadata


def get_probabilities(model, features, metadata):
    """Return one probability for every category."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)
    # Linear SVM gives scores. softmax turns them into values that add up to 100%.
    return softmax(metadata["confidence_scale"] * model.decision_function(features), axis=1)


def predict_paper(title, abstract, model, vectorizer, metadata):
    """Predict the category of one paper."""
    # Use the same preprocessing and the same vectorizer as in training
    text = preprocess(title, abstract, metadata["preprocessing_version"])
    features = vectorizer.transform([text])
    category = str(model.predict(features)[0])

    # All categories with their probability, the most likely one first
    scores = zip(model.classes_, get_probabilities(model, features, metadata)[0])
    probabilities = [{"category": str(label), "probability": round(float(score), 4)}
                     for label, score in sorted(scores, key=lambda item: item[1], reverse=True)]

    return {
        "category": category,
        "confidence": probabilities[0]["probability"],
        "probabilities": probabilities,
        "keywords": extract_keywords(title, abstract, vectorizer),
        "model": metadata["best_model_name"],
        "preprocessing_version": metadata["preprocessing_version"],
        "preprocessing_label": metadata["preprocessing_label"],
    }


if __name__ == "__main__":
    main()
