"""Tests for the experiments and the saved best model."""
import pandas as pd

from feature_extraction import TFIDF_CONFIG, extract_features
from model_evaluation import get_probabilities, load_best_model, rank_experiments
from model_training import PREDICTIONS_DIR, create_models, split_data
from preprocessing import APPROACHES, PROCESSED_DATA, REPORTS_DIR, preprocess

results = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
model, vectorizer, metadata = load_best_model()


def test_all_15_experiments_exist():
    expected = {(name, approach) for name in create_models() for approach in APPROACHES}
    assert set(zip(results["model"], results["text_version"])) == expected
    for folder in ("predictions", "classification_reports", "confusion_matrices"):
        assert len(list((REPORTS_DIR / folder).iterdir())) == 15


def test_best_model_has_highest_macro_f1():
    best = results[results["is_best"]]
    assert len(best) == 1
    best = best.iloc[0]
    assert best["macro_f1"] == results["macro_f1"].max() == metadata["macro_f1"]
    assert (best["model"], best["text_version"]) == (
        metadata["best_model_name"], metadata["preprocessing_version"])


def test_accuracy_decides_a_tie():
    ranked = rank_experiments([{"model": "A", "macro_f1": 0.8, "accuracy": 0.7},
                               {"model": "B", "macro_f1": 0.8, "accuracy": 0.9}])
    assert ranked.at[0, "model"] == "B"


def test_all_experiments_use_the_same_split():
    df = pd.read_csv(PROCESSED_DATA, keep_default_na=False)
    train, test = split_data(df)
    assert not set(train.index) & set(test.index)
    assert (len(train), len(test)) == (metadata["n_train_samples"], metadata["n_test_samples"]) == (24000, 6000)
    for path in PREDICTIONS_DIR.iterdir():
        assert pd.read_csv(path)["row"].tolist() == test.index.tolist()


def test_vectorizer_learns_from_training_text_only():
    train, test, fitted = extract_features(["red cat", "red dog"], ["red secret", "secret"], "letters_only")
    assert "secret" not in fitted.vocabulary_
    assert train.shape[1] == test.shape[1]


def test_saved_vectorizer_matches_the_model():
    assert model.n_features_in_ == len(vectorizer.vocabulary_)
    assert vectorizer.max_features == TFIDF_CONFIG["max_features"]


def test_saved_model_gives_the_reported_accuracy():
    """Predict all test papers from their original text and compare with the report."""
    _, test = split_data(pd.read_csv(PROCESSED_DATA, keep_default_na=False))
    texts = [preprocess(t, a, metadata["preprocessing_version"])
             for t, a in zip(test["title"], test["abstract"])]
    features = vectorizer.transform(texts)
    predictions = model.predict(features)
    assert round((predictions == test["label"]).mean(), 4) == metadata["accuracy"]

    # The most likely category is always the predicted category
    probabilities = get_probabilities(model, features, metadata)
    assert (model.classes_[probabilities.argmax(axis=1)] == predictions).all()
    # Confidence must be honest: on average it is close to the real accuracy
    assert abs(probabilities.max(axis=1).mean() - metadata["accuracy"]) < 0.03
