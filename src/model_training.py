"""Step 3: train five models on the three text versions (15 experiments).

Run from the project folder:  python src/model_training.py
"""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from feature_extraction import extract_features
from preprocessing import APPROACHES, PROCESSED_DATA, REPORTS_DIR, ROOT, TARGET

MODELS_DIR = ROOT / "artifacts" / "models"
VECTORIZERS_DIR = ROOT / "artifacts" / "vectorizers"
PREDICTIONS_DIR = REPORTS_DIR / "predictions"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def create_models():
    """Create the five models with fixed settings."""
    return {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(alpha=0.2, max_iter=2000),  # same as C=5
        "Linear SVM": LinearSVC(C=0.5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=15, metric="cosine", weights="distance", n_jobs=-1),
    }


def experiment_name(approach, model_name):
    """Create a file name, for example letters_only_linear_svm."""
    return f"{approach}_{model_name}".lower().replace(" ", "_").replace("-", "_")


def split_data(df):
    """Split once, so all experiments use the same training and test papers."""
    # stratify keeps the same share of each category in both parts
    return train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[TARGET])


def main():
    if not PROCESSED_DATA.exists():
        raise FileNotFoundError("Run preprocessing.py first.")
    for folder in [MODELS_DIR, VECTORIZERS_DIR, PREDICTIONS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_DATA, keep_default_na=False)
    train, test = split_data(df)
    print(f"Training papers: {len(train)}, test papers: {len(test)}")

    for approach in APPROACHES:
        print(f"\nApproach: {approach}", flush=True)
        X_train, X_test, vectorizer = extract_features(train[approach], test[approach], approach)
        joblib.dump(vectorizer, VECTORIZERS_DIR / f"{approach}.joblib")

        for model_name, model in create_models().items():
            model.fit(X_train, train[TARGET])    # learn from the training papers
            predictions = model.predict(X_test)  # predict papers the model has never seen

            # Save the model and its predictions for model_evaluation.py
            name = experiment_name(approach, model_name)
            joblib.dump(model, MODELS_DIR / f"{name}.joblib", compress=3)
            results = pd.DataFrame({"row": test.index, "actual": test[TARGET], "predicted": predictions})
            results.to_csv(PREDICTIONS_DIR / f"{name}.csv", index=False)
            print(f"  Trained: {model_name}", flush=True)

    print("\nAll 15 experiments completed. Next: python src/model_evaluation.py")


if __name__ == "__main__":
    main()
