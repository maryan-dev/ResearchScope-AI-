# 🔭 ResearchScope AI

### Intelligent Research Paper Analyzer & Classification Platform

An NLP-powered platform that analyzes scientific research papers and automatically classifies them into 10 arXiv research categories using Machine Learning.

All experimental results reported in this project are based on saved evaluation artifacts.

---

## 📖 Project Overview

ResearchScope AI is a Natural Language Processing (NLP) and Machine Learning project that predicts the research category of a scientific paper based on its **title and abstract**.

The platform also extracts important keywords and supports uploading PDF, TXT, and Markdown files.

- **Task:** Supervised Multi-Class Text Classification
- **Language:** English
- **Input:** Research paper title and abstract
- **Output:** One of 10 arXiv categories
- **Models:** Five Machine Learning algorithms
- **Dataset:** ArXiv-10
- **Best Model:** Linear SVM
- **Best Preprocessing:** Letters Only

## 🎯 Problem Statement

Thousands of scientific research papers are published every week. Manually organizing these papers into their respective research fields can be time-consuming and inconsistent.

ResearchScope AI addresses this challenge by using NLP and Machine Learning to automatically classify academic papers into relevant research categories.

## 📊 Dataset

**Dataset:** [ArXiv-10 – Hugging Face](https://huggingface.co/datasets/effectiveML/ArXiv-10)

| Property | Description |
|---|---|
| Dataset | ArXiv-10 |
| Original Size | 100,000 papers |
| Used Sample | 30,000 papers |
| License | CC BY 4.0 |
| Input Features | Title and Abstract |
| Target | Label |
| Classes | 10 |

### Research Categories

| Label | Research Field |
|---|---|
| `astro-ph` | Astrophysics |
| `cond-mat` | Condensed Matter |
| `cs` | Computer Science |
| `eess` | Electrical Engineering and Systems Science |
| `hep-ph` | High Energy Physics – Phenomenology |
| `hep-th` | High Energy Physics – Theory |
| `math` | Mathematics |
| `physics` | Physics |
| `quant-ph` | Quantum Physics |
| `stat` | Statistics |

## 🧹 Data Cleaning & Preprocessing

Three preprocessing approaches were implemented and evaluated.

| Approach | Description |
|---|---|
| Raw Text | Original title and abstract without text cleaning |
| Letters Only | Lowercasing, tokenization, stopword removal and lemmatization |
| Academic Markers | Preserves scientific expressions while cleaning normal text and replacing URLs, emails, DOIs and arXiv IDs with markers |

### Mathematical Information Preservation

Academic research contains important mathematical and scientific information.

The Academic Markers approach protects:

- Mathematical equations and LaTeX expressions.
- Scientific numbers and percentages.
- Mathematical operators.
- Scientific abbreviations.
- Units and scientific notation.

This allows the project to compare aggressive text cleaning against scientific information preservation.

## 🔤 Feature Extraction – TF-IDF

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert text into numerical features.

Configuration:

```python
TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=20000,
    min_df=2,
    sublinear_tf=True,
    lowercase=False
)
```

Each preprocessing approach uses its own TF-IDF vectorizer.

The vectorizers are fitted only on training data to prevent data leakage.

## 🤖 Machine Learning Models

Five Machine Learning algorithms were implemented:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (Linear SVM)
4. Random Forest
5. K-Nearest Neighbors (KNN)

A total of **15 experiments** were conducted using five models and three preprocessing approaches.

## ⚙️ Experimental Setup

| Parameter | Value |
|---|---|
| Dataset Size | 30,000 |
| Training Samples | 24,000 |
| Testing Samples | 6,000 |
| Test Size | 20% |
| Random State | 42 |
| Stratification | Enabled |
| Feature Extraction | TF-IDF |
| Evaluation | 5 metrics |

### Evaluation Metrics

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score

## 📈 Model Comparison

The following table shows the best-performing configurations from the 15 experiments.

| Rank | Model | Preprocessing | Accuracy | Macro F1 |
|---:|---|---|---:|---:|
| 🥇 1 | Linear SVM | Letters Only | **0.8412** | **0.8402** |
| 2 | Logistic Regression | Letters Only | 0.8398 | 0.8400 |
| 3 | Logistic Regression | Raw Text | 0.8390 | 0.8394 |
| 4 | Linear SVM | Raw Text | 0.8365 | 0.8357 |
| 5 | Naive Bayes | Letters Only | 0.8325 | 0.8316 |
| 6 | Logistic Regression | Academic Markers | 0.8307 | 0.8309 |
| 7 | Linear SVM | Academic Markers | 0.8308 | 0.8300 |
| 8 | Naive Bayes | Raw Text | 0.8210 | 0.8203 |
| 9 | Naive Bayes | Academic Markers | 0.8143 | 0.8133 |
| 10 | KNN | Letters Only | 0.8170 | 0.8126 |
| 11 | KNN | Academic Markers | 0.8082 | 0.8032 |
| 12 | KNN | Raw Text | 0.8038 | 0.7986 |
| 13 | Random Forest | Letters Only | 0.7940 | 0.7901 |
| 14 | Random Forest | Raw Text | 0.7608 | 0.7562 |
| 15 | Random Forest | Academic Markers | 0.7608 | 0.7551 |

### 🏆 Best Model

**Linear SVM + Letters Only**

| Metric | Result |
|---|---:|
| Accuracy | 84.12% |
| Macro Precision | 84.01% |
| Macro Recall | 84.12% |
| Macro F1-score | 84.02% |
| Weighted F1-score | 84.01% |

**Model Selection Rule:** The model with the highest Macro F1-score was selected. Accuracy was used as the tie-breaker.

The difference between Linear SVM and Logistic Regression was very small.

> Note: Linear SVM produces decision scores rather than calibrated probabilities. Therefore, the application does not present these scores as confidence percentages.

## 💻 Application Features

- Research paper classification.
- PDF, TXT and Markdown file uploads.
- Automatic extraction of titles and abstracts.
- Keyword extraction.
- Predicted arXiv category.
- Ranked alternative categories.
- Model and preprocessing information.
- Model comparison information.
- REST API powered by FastAPI.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| NLTK | Natural Language Processing |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| FastAPI | Backend API |
| React | Frontend development |
| Tailwind CSS | UI styling |
| Joblib | Model serialization |

## 📁 Project Structure

```text
Research_Ai/
│
├── README.md
├── project_paper.md
│
├── artifacts/
│   ├── models/
│   ├── vectorizers/
│   ├── reports/
│   └── backup/
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── backend/
│   ├── src/
│   │   ├── data_inspection.py
│   │   ├── preprocessing.py
│   │   ├── feature_extraction.py
│   │   ├── model_training.py
│   │   └── model_evaluation.py
│   │
│   ├── main.py
│   ├── file_reader.py
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
└── tests/
```

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/maryan-dev/ResearchScope-AI.git
cd ResearchScope-AI
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 5. Download NLTK Resources

```bash
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 averaged_perceptron_tagger_eng maxent_ne_chunker_tab words
```

### 6. Install Frontend Dependencies

```bash
cd frontend
npm install
```

## ⚙️ Run the Machine Learning Pipeline

Run these commands from the project root:

```bash
python backend/src/data_inspection.py

python backend/src/preprocessing.py

python backend/src/model_training.py

python backend/src/model_evaluation.py
```

## 🌐 Run the Application

### Backend

```bash
python -m uvicorn backend.main:app --reload --port 8000
```

API documentation:

http://localhost:8000/docs

### Frontend

Open another terminal:

```bash
cd frontend
npm run dev
```

Application:

http://localhost:5173

## 🔌 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Check model status |
| `/predict` | POST | Predict research category |
| `/extract` | POST | Extract paper content |
| `/models/comparison` | GET | View model comparisons |
| `/models/best` | GET | View the selected model |
| `/categories` | GET | View research categories |

## 🧪 Testing

Backend:

```bash
.venv\Scripts\python -m pytest tests
```

Frontend:

```bash
npm test
```

## ⚠️ Limitations

- The system supports only 10 research categories.
- Each paper receives one predicted category.
- Approximately 16% of test papers are misclassified.
- TF-IDF does not fully understand contextual meaning or word order.
- Some research fields have overlapping terminology.
- Evaluation uses one stratified train-test split.

## 🔮 Future Improvements

- Expand the dataset to all 100,000 papers.
- Implement cross-validation.
- Explore scientific language models such as SciBERT.
- Support multi-label classification.
- Improve classification of overlapping research fields.
- Explore contextual embeddings and transformer architectures.

## 📚 References

1. Farhangi et al. (2022). *Protoformer: Embedding Prototypes for Transformers.* [arXiv:2206.12710](https://arxiv.org/abs/2206.12710)
2. [ArXiv-10 Dataset – Hugging Face](https://huggingface.co/datasets/effectiveML/ArXiv-10)
3. Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.*
4. Salton & Buckley (1988). *Term-weighting approaches in automatic text retrieval.*
5. Bird, Klein & Loper (2009). *Natural Language Processing with Python.*

---

## 👩‍💻 Author

**Maryan Mohamed Adam**

- GitHub: [@maryan-dev](https://github.com/maryan-dev)
- Project: ResearchScope AI

**Author:** Maryan Mohamed Adam

© 2026 Maryan Mohamed Adam. All rights reserved.
