# 🔭 ResearchScope AI

🧠 **Intelligent Research Paper Analyzer & Classification Platform**

All results in this document come from the files in `artifacts/`. Nothing is estimated.

## 📖 1. Project overview

ResearchScope AI reads the **title and abstract** of a scientific paper and predicts which of
**10 arXiv research categories** it belongs to. It also shows key terms from the paper and can read
the title and abstract from a PDF, TXT or MD file.

- 🏷️ **Task type:** supervised, single-label, multi-class text classification (10 classes)
- 🌍 **Language:** English
- 📝 **Input:** title and abstract. **Output:** one arXiv category.
- 👥 **Users:** students, researchers and librarians who need to sort papers by field

The full report is in [Document/project_paper.md](Document/project_paper.md).

| Part | Folder | Technology |
|---|---|---|
| NLP and machine learning | `src/` | Python, NLTK, scikit-learn |
| API | `backend/` | FastAPI |
| Web page | `frontend/` | React, Tailwind CSS |

## 🎯 2. Problem statement

Thousands of new papers appear every week. Sorting them by hand is slow and inconsistent. This
project learns to do it from labelled examples. The task is **multi-class text classification**:
one paper goes in, one of 10 categories comes out.

## 📊 3. Dataset

| Item | Value |
|---|---|
| Name | **ArXiv-10**, [`effectiveML/ArXiv-10`](https://huggingface.co/datasets/effectiveML/ArXiv-10) on Hugging Face |
| License | CC BY 4.0 |
| Original paper | Farhangi et al., *Protoformer*, PAKDD 2022 ([arXiv:2206.12710](https://arxiv.org/abs/2206.12710)) |
| Used here | A random sample of 30,000 of the 100,000 papers |
| Text columns | `title`, `abstract` |
| Target column | `label` |

| Label | arXiv archive | Papers | Share |
|---|---|---:|---:|
| `astro-ph` | Astrophysics | 2,985 | 10.0% |
| `cond-mat` | Condensed Matter | 2,993 | 10.0% |
| `cs` | Computer Science | 2,987 | 10.0% |
| `eess` | Electrical Engineering and Systems Science | 3,073 | 10.2% |
| `hep-ph` | High Energy Physics – Phenomenology | 3,017 | 10.1% |
| `hep-th` | High Energy Physics – Theory | 2,977 | 9.9% |
| `math` | Mathematics | 2,979 | 9.9% |
| `physics` | Physics | 3,003 | 10.0% |
| `quant-ph` | Quantum Physics | 3,019 | 10.1% |
| `stat` | Statistics | 2,967 | 9.9% |

## 🧹 4. Data inspection and cleaning

**Inspection** (`src/data_inspection.py`) checks columns, missing values, duplicates, class
distribution and text length. Result: no missing values and no duplicates. A paper has 164.5 words on
average (minimum 11, median 160, maximum 371).

**Cleaning** (in `src/preprocessing.py`) removes papers with a missing title, abstract or label, and
duplicate papers. It never changes the text. Because the dataset had no bad rows, all 30,000 papers
were kept. The raw file is never modified.

## 🧪 5. Three preprocessing approaches

`src/preprocessing.py` prepares the same papers in three independent ways.

| Approach | What it does | Average words | Different words |
|---|---|---:|---:|
| **Raw Text** | Joins title and abstract. Changes nothing. | 164.5 | 235,444 |
| **Letters Only** | Lowercase, letters only, tokenization, stopword removal, lemmatization | 107.1 | 52,767 |
| **Academic Markers** | Replaces links with markers, cleans normal words, keeps all science | 167.3 | 147,383 |

Example: `The networks reach p < 0.05 for $E = mc^2$, see https://x.org`

| Approach | Result |
|---|---|
| Letters Only | `network reach p e mc see http x org` |
| Academic Markers | `the network reach p < 0.05 for $E = mc^2$ see [URL]` |

Academic Markers inserted 361 `[URL]`, 5 `[EMAIL]`, 16 `[DOI]` and 289 `[ARXIV_ID]` markers.

## 🧮 6. Mathematical information preservation

Academic Markers hides every formula before cleaning and puts it back afterwards, so cleaning
cannot damage it. Names, units and symbols (`GeV`, `SU(2)`, `x²`, `10⁻³`, `α`) are not lowercased
or lemmatized.

The report `artifacts/reports/preprocessing_report.txt` counts scientific items before and after:

| Item | In the original text | Kept by Academic Markers | Kept by Letters Only |
|---|---:|---:|---:|
| Numbers | 100,851 | 100% | 0% |
| Percentages | 3,913 | 100% | 0% |
| LaTeX commands | 56,393 | 100% | 0% |
| Math operators | 15,929 | 100% | 0% |
| Abbreviations (capital letters) | 84,229 | 100% | 0% |

Letters Only keeps the letters of an abbreviation, but in lowercase. This dataset writes math in
LaTeX and has no Unicode symbols such as `α` or `x²`. Those are checked with small examples in
`tests/test_preprocessing.py`.

## 🔤 7. TF-IDF feature extraction

TF-IDF gives a high value to words that are frequent in one paper but rare in the others.

```python
TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2, sublinear_tf=True, lowercase=False)
```

Each approach has its own vectorizer. It is **fitted on the training papers only**, and the test papers
are only transformed. The vocabulary size is 20,000 for all three.

## 🤖 8. Five models

| Model | Idea | Settings |
|---|---|---|
| Multinomial Naive Bayes | Uses word probabilities per class | `alpha=0.1` |
| Logistic Regression | Learns a weight for every word and class | `alpha=0.2` (same as `C=5`) |
| Linear SVM | Finds the widest gap between classes | `C=0.5` |
| Random Forest | Many decision trees vote | 300 trees |
| K-Nearest Neighbors | The 15 most similar papers vote | cosine distance |

The settings were fixed before the experiments and not tuned on the test set.

## ⚙️ 9. Experimental setup

- 5 models × 3 approaches = **15 experiments**.
- One split for all: 24,000 training papers and 6,000 test papers (`test_size=0.2`,
  `random_state=42`, stratified).
- Metrics: accuracy, macro precision, macro recall, macro F1 and weighted F1.

## 📈 10. Model comparison

| Rank | Model | Preprocessing | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 |
|---:|---|---|---:|---:|---:|---:|---:|
| **1** | **Linear SVM** | **Letters Only** | **0.8412** | **0.8401** | **0.8412** | **0.8402** | **0.8401** |
| 2 | Logistic Regression | Letters Only | 0.8398 | 0.8404 | 0.8399 | 0.8400 | 0.8399 |
| 3 | Logistic Regression | Raw Text | 0.8390 | 0.8402 | 0.8391 | 0.8394 | 0.8393 |
| 4 | Linear SVM | Raw Text | 0.8365 | 0.8356 | 0.8366 | 0.8357 | 0.8356 |
| 5 | Multinomial Naive Bayes | Letters Only | 0.8325 | 0.8326 | 0.8326 | 0.8316 | 0.8316 |
| 6 | Logistic Regression | Academic Markers | 0.8307 | 0.8314 | 0.8307 | 0.8309 | 0.8308 |
| 7 | Linear SVM | Academic Markers | 0.8308 | 0.8299 | 0.8309 | 0.8300 | 0.8299 |
| 8 | Multinomial Naive Bayes | Raw Text | 0.8210 | 0.8218 | 0.8212 | 0.8203 | 0.8202 |
| 9 | Multinomial Naive Bayes | Academic Markers | 0.8143 | 0.8146 | 0.8145 | 0.8133 | 0.8132 |
| 10 | K-Nearest Neighbors | Letters Only | 0.8170 | 0.8156 | 0.8170 | 0.8126 | 0.8126 |
| 11 | K-Nearest Neighbors | Academic Markers | 0.8082 | 0.8075 | 0.8081 | 0.8032 | 0.8031 |
| 12 | K-Nearest Neighbors | Raw Text | 0.8038 | 0.8027 | 0.8038 | 0.7986 | 0.7985 |
| 13 | Random Forest | Letters Only | 0.7940 | 0.7923 | 0.7941 | 0.7901 | 0.7900 |
| 14 | Random Forest | Raw Text | 0.7608 | 0.7597 | 0.7609 | 0.7562 | 0.7561 |
| 15 | Random Forest | Academic Markers | 0.7608 | 0.7588 | 0.7609 | 0.7551 | 0.7549 |

Letters Only gave the best result for **every** model. Academic Markers keeps the scientific content
but did not score higher: with only 20,000 features, symbols and numbers take the place of useful words.

![Model comparison](artifacts/reports/model_comparison.png)

Every experiment also has its own files in `artifacts/reports/classification_reports/` and
`artifacts/reports/confusion_matrices/`.

## 🏆 11. Best model selection

**Rule** (`src/model_evaluation.py`): the highest **Macro F1** wins. If two are equal, the higher
accuracy wins.

🥇 **Winner: Linear SVM on Letters Only**, with Macro F1 **0.8402** and accuracy **0.8412**.

The lead over Logistic Regression (0.8400) is only 0.0002, so the two are practically tied.

**Confidence.** Linear SVM gives scores, not percentages. `model_evaluation.py` learns one number from
the training papers that turns the scores into percentages. This does not change any prediction. On the
test papers the average confidence is 85.3% and the real accuracy is 84.1%, so the values are realistic.
The web page also shows the two nearest categories. The correct category is the prediction or one of
these two for 97.6% of the test papers.

All 15 models are saved in `artifacts/models/`, and one vectorizer per approach in
`artifacts/vectorizers/`. The winner is copied to `best_model.joblib` and `best_vectorizer.joblib`.

## 💻 12. Installation

You need Python 3.11+ (developed on 3.14) and Node.js 20+. Run in PowerShell from `Research_Ai/`:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r backend\requirements.txt
.venv\Scripts\python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 averaged_perceptron_tagger_eng maxent_ne_chunker_tab words
cd frontend
npm install
```

## 🚀 13. Run the machine learning pipeline

Run from the project folder, in this order. The trained model is already included, so this is optional.

```powershell
.venv\Scripts\python src\data_inspection.py
.venv\Scripts\python src\preprocessing.py
.venv\Scripts\python src\model_training.py
.venv\Scripts\python src\model_evaluation.py
```

On an 8-core laptop, preprocessing takes about 2 minutes, and training and evaluation about 5 to 10 minutes.
`feature_extraction.py` is used by the other files, so you do not run it yourself.

## 🌐 14. Run the application

Backend, from the project folder (API docs: http://localhost:8000/docs):

```powershell
.venv\Scripts\python -m uvicorn backend.main:app --reload --port 8000
```

Frontend, in a second terminal (open http://localhost:5173):

```powershell
cd frontend
npm run dev
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Is the model loaded? |
| `POST /predict` | Predict the category of a title and abstract |
| `POST /extract` | Read the title and abstract from a file |
| `GET /models/comparison`, `GET /models/best`, `GET /categories` | Model information |

Tests: `.venv\Scripts\python -m pytest tests` (83 tests), and `npm test` in `frontend/` (10 tests).

## 🔮 15. Example predictions on new text

These are real outputs of the saved model. None of these papers is in the dataset.

| Paper | Real category | Predicted | Confidence | Next category |
|---|---|---|---:|---|
| Attention Is All You Need (1706.03762) | `cs` | `cs` ✅ | 85.9% | `eess` 7.0% |
| Planck 2018 results. VI. (1807.06209) | `astro-ph` | `astro-ph` ✅ | 99.9% | `hep-ph` 0.0% |
| A Quantum Approximate Optimization Algorithm (1411.4028) | `quant-ph` | `quant-ph` ✅ | 98.4% | `math` 0.6% |
| UMAP: Uniform Manifold Approximation (1802.03426) | `stat` | `stat` ✅ | 44.8% | `eess` 18.7% |
| Conv-TasNet: Speech Separation (1809.07454) | `cs` | `eess` ❌ | 100.0% | `astro-ph` 0.0% |

The last example shows that a high confidence can still be wrong. Conv-TasNet is also listed in `eess`,
so the model named a field the paper belongs to.

## ✅ 16. Results summary

Fifteen experiments were compared on 6,000 unseen papers. The best one, Linear SVM on Letters Only,
reached a Macro F1 of 0.8402 and an accuracy of 0.8412. Most mistakes are between fields that really
overlap, such as `cs` and `eess`.

## ⚠️ 17. Limitations and future improvements

**Limitations**

- Only 10 categories. A biology paper is still forced into one of them.
- About 16% of the test papers are classified wrongly. The weakest classes are `physics` (F1 0.661)
  and `cs` (0.732). The most common mistake is `cs` predicted as `eess` (84 papers).
- One label per paper, although many papers belong to several fields.
- TF-IDF does not understand meaning or word order.
- One random split, so very small score differences do not mean much.

💡 **Future improvements:** use all 100,000 papers, cross-validation, scientific language models such as
SciBERT, and several labels per paper.

## 📁 Project structure

```
Research_Ai/
├── README.md
├── Document/              project_paper.md
├── artifacts/
│   ├── models/            15 models, best_model.joblib, model_metadata.json
│   ├── vectorizers/       one TF-IDF vectorizer per approach, best_vectorizer.joblib
│   ├── reports/           comparison, predictions, classification reports, confusion matrices
│   └── backup/            earlier versions of the project
├── dataset/
│   ├── raw/               arxiv10_raw.csv (never modified)
│   └── processed/         research_papers_processed.csv
├── src/
│   ├── data_inspection.py      look at the raw data
│   ├── preprocessing.py        clean the data, create the three text versions
│   ├── feature_extraction.py   TF-IDF and keywords
│   ├── model_training.py       train the 15 experiments
│   └── model_evaluation.py     compare, choose the best model, predict new papers
├── backend/
│   ├── main.py                 the API
│   ├── file_reader.py          read uploaded PDF, TXT and MD files
│   └── requirements.txt
├── frontend/              React and Tailwind CSS
└── tests/                 automatic tests
```

## 📚 References

1. Farhangi, A., Sui, N., Hua, N., Bai, H., Huang, A., Guo, Z. (2022). *Protoformer: Embedding
   Prototypes for Transformers.* PAKDD 2022. [arXiv:2206.12710](https://arxiv.org/abs/2206.12710)
2. ArXiv-10 dataset, Hugging Face `effectiveML/ArXiv-10`, CC BY 4.0. https://huggingface.co/datasets/effectiveML/ArXiv-10
3. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830.
4. Salton, G., Buckley, C. (1988). *Term-weighting approaches in automatic text retrieval.*
   Information Processing & Management 24(5), 513–523.
5. Bird, S., Klein, E., Loper, E. (2009). *Natural Language Processing with Python.* O'Reilly (NLTK).
6. Miller, G. A. (1995). *WordNet: A Lexical Database for English.* Communications of the ACM 38(11).
7. arXiv category taxonomy. https://arxiv.org/category_taxonomy
#   R e s e a r c h S c o p e - A I -  
 