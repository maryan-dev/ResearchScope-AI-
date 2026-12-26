"""Step 2: turn text into numbers with TF-IDF, and find keywords.

TF-IDF gives a high value to a word that is frequent in one paper
but rare in the other papers. Such words describe the topic well.
"""
import math
import re
from collections import Counter, defaultdict

from nltk import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing import get_stopwords, lemmatize

TFIDF_CONFIG = {
    "ngram_range": (1, 2),   # single words and pairs of words
    "max_features": 20000,   # keep the 20,000 most frequent terms
    "min_df": 2,             # ignore terms found in only one paper
    "sublinear_tf": True,    # a word used 10 times is not 10 times more important
    "lowercase": False,      # preprocessing already decided about lowercase
}


def create_vectorizer(approach):
    """Create a new TF-IDF vectorizer for one approach."""
    if approach == "raw_text":
        return TfidfVectorizer(**TFIDF_CONFIG)  # the normal scikit-learn word pattern
    # The other texts are already split into words, so split only at spaces.
    # This keeps terms such as [URL], tf-idf and 10⁻³ in one piece.
    return TfidfVectorizer(**TFIDF_CONFIG, token_pattern=r"\S+")


def extract_features(train_text, test_text, approach):
    """Return the train features, the test features and the vectorizer."""
    vectorizer = create_vectorizer(approach)
    # fit: learn the vocabulary from the training papers only
    X_train = vectorizer.fit_transform(train_text)
    # transform: use that vocabulary on the test papers, without learning from them
    X_test = vectorizer.transform(test_text)
    return X_train, X_test, vectorizer


# ----- Keywords -----
# Keywords are 1-2 word phrases from the paper, ranked by TF-IDF.
# They are only shown to the user. The prediction does not use them.

# Words that are common in every abstract and say nothing about the topic
COMMON_WORDS = {
    "paper", "article", "work", "study", "studies", "result", "results", "method",
    "methods", "approach", "approaches", "use", "new", "novel", "way", "case", "cases",
    "number", "type", "types", "order", "terms", "term", "part", "set", "sets", "lot",
    "kind", "fact", "addition", "respect", "context", "aspect", "aspects", "example",
    "first", "second", "different", "various", "several", "many", "general", "recent",
    "significant", "important", "high", "large", "small", "low", "good", "better", "best",
    "possible", "previous", "present", "existing", "current", "certain", "further",
    "able", "due", "need", "problem", "problems", "task", "tasks", "performance",
    "state-of-the-art", "experiment", "experiments", "analysis", "framework",
}

NOUNS = {"NN", "NNS", "NNP", "NNPS"}
NOUNS_AND_ADJECTIVES = NOUNS | {"JJ", "JJR", "JJS", "VBG", "VBN"}
WORD_OR_SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*|[^\sA-Za-z]")


def find_phrases(text):
    """Return groups of neighbouring nouns and adjectives with their POS tags."""
    words = WORD_OR_SYMBOL.findall(text)
    # Lowercase helps the tagger with titles, but abbreviations stay as they are
    tagged = pos_tag([w if w.isupper() and len(w) > 1 else w.lower() for w in words])

    phrases, current = [], []
    for word, (_, tag) in zip(words, tagged):
        lower = word.lower()
        if (len(word) >= 3 and tag in NOUNS_AND_ADJECTIVES
                and lower not in get_stopwords() and lower not in COMMON_WORDS):
            current.append((word, tag))
        elif current:
            phrases.append(current)
            current = []
    return phrases + [current] if current else phrases


def display_form(word):
    """Keep names such as BERT, M31 and LiDAR. Lowercase the other words."""
    is_name = word.isupper() or any(char.isupper() for char in word[1:])
    return word if is_name else word.lower()


def remove_plural_s(word):
    """Join simple plurals that WordNet does not know: skyrmions -> skyrmion."""
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def extract_keywords(title, abstract, vectorizer, limit=10):
    """Return the most important phrases of one paper, best first."""
    vocabulary = vectorizer.vocabulary_
    counts = Counter()              # how often each phrase appears
    vocabulary_term = {}            # how the phrase is written in the TF-IDF vocabulary
    written = defaultdict(Counter)  # how the phrase is written in the paper

    for text, weight in ((title, 2), (abstract, 1)):  # title words count double
        for phrase in find_phrases(text):
            for size in (1, 2):
                for start in range(len(phrase) - size + 1):
                    part = phrase[start:start + size]
                    if part[-1][1] not in NOUNS:  # a keyword must end with a noun
                        continue
                    words = [word for word, _ in part]
                    lemmas = [lemmatize(w) for w in re.findall(r"[a-z]+", " ".join(words).lower())]
                    if not 1 <= len(lemmas) <= 2:
                        continue

                    key = " ".join(remove_plural_s(word) for word in lemmas)
                    counts[key] += weight
                    written[key][" ".join(display_form(word) for word in words)] += 1
                    # The vocabulary can contain "time frequency" or "time-frequency"
                    whole_words = " ".join(lemmatize(word.lower()) for word in words)
                    for term in (" ".join(lemmas), whole_words, " ".join(words).lower()):
                        if term in vocabulary:
                            vocabulary_term[key] = term
                            break

    # Score = frequency in this paper x rarity in the training papers (IDF)
    scores = {}
    for key, count in counts.items():
        if key in vocabulary_term:
            idf = vectorizer.idf_[vocabulary[vocabulary_term[key]]]
        elif count >= 2:
            idf = vectorizer.idf_.max()  # a new phrase must appear at least twice
        else:
            continue
        scores[key] = (1 + math.log(count)) * idf

    keywords, used = [], []
    for key in sorted(scores, key=lambda k: (-scores[k], k)):
        words = set(key.split())
        # Skip "matter" if "dark matter" is already in the list
        if any(words <= other or other <= words for other in used):
            continue
        used.append(words)
        keywords.append(written[key].most_common(1)[0][0])
    return keywords[:limit]
