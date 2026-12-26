# ResearchScope AI: Classifying Research Papers with Natural Language Processing

**Author:** Maryan Mohamed Adam

**Abstract.** ResearchScope AI predicts the arXiv category of a scientific paper from its title and
abstract. We used 30,000 papers from ArXiv-10 and compared three preprocessing approaches and five
models, which gives 15 experiments on one shared train/test split. A Linear SVM on Letters Only text was
best, with a Macro F1 of 0.8402 and an accuracy of 0.8412 on 6,000 unseen papers.

## 1. Problem Statement and Motivation

Thousands of new papers are published every week. They must be sorted by field before people can
search them, review them or build reading lists. Doing this by hand is slow, and two people often sort
the same paper differently.

This project solves the problem with **supervised multi-class text classification**. The input is an English
title and abstract. The output is one of ten arXiv categories: `astro-ph`, `cond-mat`, `cs`, `eess`,
`hep-ph`, `hep-th`, `math`, `physics`, `quant-ph` or `stat`.

Students and researchers can use it to organize papers, and librarians can use it to get a first label for
new documents. It matters because a fast and consistent first label saves time and makes research easier to
find. The title and abstract are a good input because they are short, public and describe the main idea.

## 2. Dataset and Preprocessing

### 2.1 Dataset

We used **ArXiv-10** from Hugging Face (`effectiveML/ArXiv-10`, license CC BY 4.0), introduced by Farhangi
et al. [1]. The full dataset has 100,000 papers. We used a random sample of **30,000 papers**. The text
columns are `title` and `abstract`, and the target column is `label`.

### 2.2 Exploration

- There are no missing values and no duplicate papers.
- The ten categories are balanced: the smallest has 2,967 papers (`stat`) and the largest 3,073 (`eess`).
- A title and abstract together have 164.5 words on average (minimum 11, median 160, maximum 371).
- Many abstracts contain LaTeX formulas, numbers, abbreviations and links.

### 2.3 Cleaning and preprocessing

Cleaning removes papers with a missing title, abstract or label, and duplicate papers. No paper had these
problems, so all 30,000 were kept. We then prepared the text in three independent ways:

- **Raw Text:** the title and abstract are joined, and nothing else is changed. This is the baseline.
- **Letters Only:** the text is lowercased, everything except letters is removed, and the text is split into
  words. Stopwords are removed and words are lemmatized with WordNet (*networks* becomes *network*).
- **Academic Markers:** links are replaced by `[URL]`, `[EMAIL]`, `[DOI]` and `[ARXIV_ID]`, and normal words
  are lowercased and lemmatized. Formulas, numbers, units and symbols stay as they were written.

*Table 1. Effect of preprocessing on the 30,000 papers.*

| Approach | Average words | Different words | Numbers kept | LaTeX commands kept |
|---|---:|---:|---:|---:|
| Raw Text | 164.5 | 235,444 | 100% | 100% |
| Letters Only | 107.1 | 52,767 | 0% | 0% |
| Academic Markers | 167.3 | 147,383 | 100% | 100% |

### 2.4 Features

Text was converted to numbers with **TF-IDF**. It gives a high value to words that are frequent in one paper
but rare in others. We used single words and word pairs, at most 20,000 features, `min_df=2` and
`sublinear_tf=True`. The vectorizer was fitted on the training papers only, so no information from the test
papers was used.

## 3. Approaches

We trained five models on each of the three text versions. The settings were fixed before the experiments
and were not tuned on the test set.

- **Multinomial Naive Bayes** (`alpha=0.1`) calculates how likely each word is in each category and picks the
  most probable category. We chose it because it is a simple and very fast baseline for text.
- **Logistic Regression** (`alpha=0.2`, the same as `C=5`) learns a weight for every word and category. We
  chose it because it is a strong linear model and its weights are easy to interpret.
- **Linear SVM** (`C=0.5`) looks for the boundary with the widest gap between categories. We chose it because it
  is known to work well when there are thousands of features, as in text [2].
- **Random Forest** (300 trees) combines the votes of many decision trees. We chose it to test whether a
  non-linear model finds patterns that linear models miss.
- **K-Nearest Neighbors** (`k=15`, cosine distance) finds the 15 most similar training papers and lets them
  vote. We chose it because it uses similarity directly and needs almost no training.

## 4. Results and Discussion

### 4.1 Setup

The papers were split once into 24,000 training and 6,000 test papers (`random_state=42`, stratified). All 15
experiments used the same split. **Selection rule:** the highest Macro F1 wins, and accuracy decides a tie.
Macro F1 gives every category the same importance.

### 4.2 Comparison

*Table 2. All 15 experiments on the 6,000 test papers.*

| Rank | Model | Preprocessing | Accuracy | Macro P | Macro R | Macro F1 |
|---:|---|---|---:|---:|---:|---:|
| **1** | **Linear SVM** | **Letters Only** | **0.8412** | **0.8401** | **0.8412** | **0.8402** |
| 2 | Logistic Regression | Letters Only | 0.8398 | 0.8404 | 0.8399 | 0.8400 |
| 3 | Logistic Regression | Raw Text | 0.8390 | 0.8402 | 0.8391 | 0.8394 |
| 4 | Linear SVM | Raw Text | 0.8365 | 0.8356 | 0.8366 | 0.8357 |
| 5 | Multinomial Naive Bayes | Letters Only | 0.8325 | 0.8326 | 0.8326 | 0.8316 |
| 6 | Logistic Regression | Academic Markers | 0.8307 | 0.8314 | 0.8307 | 0.8309 |
| 7 | Linear SVM | Academic Markers | 0.8308 | 0.8299 | 0.8309 | 0.8300 |
| 8 | Multinomial Naive Bayes | Raw Text | 0.8210 | 0.8218 | 0.8212 | 0.8203 |
| 9 | Multinomial Naive Bayes | Academic Markers | 0.8143 | 0.8146 | 0.8145 | 0.8133 |
| 10 | K-Nearest Neighbors | Letters Only | 0.8170 | 0.8156 | 0.8170 | 0.8126 |
| 11 | K-Nearest Neighbors | Academic Markers | 0.8082 | 0.8075 | 0.8081 | 0.8032 |
| 12 | K-Nearest Neighbors | Raw Text | 0.8038 | 0.8027 | 0.8038 | 0.7986 |
| 13 | Random Forest | Letters Only | 0.7940 | 0.7923 | 0.7941 | 0.7901 |
| 14 | Random Forest | Raw Text | 0.7608 | 0.7597 | 0.7609 | 0.7562 |
| 15 | Random Forest | Academic Markers | 0.7608 | 0.7588 | 0.7609 | 0.7551 |

**Linear SVM on Letters Only is the best experiment.** The two linear models lead because TF-IDF creates many
features, and a simple linear boundary separates such data well. Random Forest was the weakest, because each
tree sees only a few of the 20,000 features at a time. The Linear SVM leads Logistic Regression by only 0.0002,
so the two models are practically tied, and a different split could change their order.

### 4.3 Preprocessing comparison

*Table 3. Macro F1 by preprocessing approach.*

| Model | Raw Text | Letters Only | Academic Markers |
|---|---:|---:|---:|
| Linear SVM | 0.8357 | **0.8402** | 0.8300 |
| Logistic Regression | 0.8394 | **0.8400** | 0.8309 |
| Multinomial Naive Bayes | 0.8203 | **0.8316** | 0.8133 |
| K-Nearest Neighbors | 0.7986 | **0.8126** | 0.8032 |
| Random Forest | 0.7562 | **0.7901** | 0.7551 |
| Average | 0.8100 | **0.8229** | 0.8065 |

Letters Only was best for **every** model. It joins different forms of a word and removes noise, so the 20,000
features contain more useful topic words. Random Forest gained the most (+0.034 over Raw Text). Academic
Markers kept all scientific notation but did not improve the scores. Symbols and numbers used space in the
limited vocabulary, and topic words matter more than notation for this task.

### 4.4 Confidence

A Linear SVM gives scores, not percentages. We used cross-validation on the training papers to find one scale
that turns the scores into percentages without changing any prediction. On the test papers the average
confidence was 85.3% and the accuracy 84.1%. Of the 3,643 papers with more than 90% confidence, 95.4% were
correct.

## 5. Error Analysis and Examples

The best model was wrong for 953 of the 6,000 test papers. The strongest categories are `astro-ph` (F1 0.944)
and `hep-ph` (0.931). The weakest are `cs` (0.732) and `physics` (0.661). The most common mistakes are:

| Real category | Predicted | Papers |
|---|---|---:|
| `cs` | `eess` | 84 |
| `physics` | `cond-mat` | 69 |
| `eess` | `cs` | 59 |
| `stat` | `cs` | 57 |
| `cond-mat` | `physics` | 56 |

**Pattern.** The mistakes are between fields that share the same words. Machine learning and signal processing
appear in both `cs` and `eess`. The `physics` category is a mixture of many topics, so it has few words of its
own. For example, *"On the Universality of the Double Descent Peak in Ridgeless Regression"* (`stat`) was
predicted as `cs`, although both labels are reasonable.

**Sanity check.** We tested twelve well-known papers that are not in the dataset. The real category is the main
category on arXiv. Eleven of twelve were correct. Table 4 shows six of them.

*Table 4. Predictions on new papers.*

| Paper | Real | Predicted | Confidence |
|---|---|---|---:|
| Attention Is All You Need | `cs` | `cs` | 85.9% |
| Planck 2018 results. VI. Cosmological parameters | `astro-ph` | `astro-ph` | 99.9% |
| The entropy formula for the Ricci flow | `math` | `math` | 98.0% |
| A Quantum Approximate Optimization Algorithm | `quant-ph` | `quant-ph` | 98.4% |
| UMAP: Uniform Manifold Approximation and Projection | `stat` | `stat` | 44.8% |
| Conv-TasNet (speech separation) | `cs` | `eess` | 100.0% |

The model was unsure about UMAP, which mixes statistics and computer science. Its only mistake was
Conv-TasNet, and it was very confident. That paper is also listed under `eess` on arXiv. This shows that a
high confidence is not a guarantee.

## 6. Limitations and Lessons Learned

**Where the model fails.** It is weak for papers that belong to several fields, because it can give only one
label. TF-IDF does not understand meaning, synonyms or word order.

**What data it has not seen.** The model knows only ten categories. A biology or economics paper is still
forced into one of them. New terms that were not in the training papers are ignored. It was trained only on
English titles and abstracts, not on full papers.

**Challenges.** Formulas had to be protected during cleaning. Training and prediction had to use exactly the same
preprocessing. PDF files have many layouts, so finding the title and abstract does not always work.

**Lessons learned.** Simple preprocessing was better than the more complex scientific version, so ideas must be
tested and not assumed. Simple linear models can beat more complex ones on text. A fair comparison needs one
shared split and a selection rule that is chosen in advance.

**What we would improve.** We would use all 100,000 papers, apply cross-validation to measure how stable the
results are, allow several labels per paper, and try a scientific language model such as SciBERT.

## References

1. Farhangi, A. et al. (2022). *Protoformer: Embedding Prototypes for Transformers.* PAKDD 2022. arXiv:2206.12710.
2. Joachims, T. (1998). *Text categorization with Support Vector Machines.* ECML 1998.
3. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
4. Bird, S., Klein, E., Loper, E. (2009). *Natural Language Processing with Python.* O'Reilly.
