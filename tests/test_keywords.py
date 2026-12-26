import hashlib

from nltk.corpus import stopwords

from feature_extraction import extract_keywords
from model_evaluation import BEST_VECTORIZER, load_best_model

TITLE = "Neutrino oscillations in the Super-Kamiokande detector"
ABSTRACT = (
    "We report measurements of atmospheric neutrino oscillations using the "
    "Super-Kamiokande water Cherenkov detector. The oscillation parameters are "
    "extracted from the zenith angle distribution of muon neutrino events, and "
    "the results favour a normal mass hierarchy."
)


def _vectorizer():
    return load_best_model()[1]


def test_keywords_come_from_the_submitted_text():
    kws = extract_keywords(TITLE, ABSTRACT, _vectorizer())
    assert 5 <= len(kws) <= 10
    text = f"{TITLE} {ABSTRACT}".lower()
    for kw in kws:
        # every word of every keyword appears in the paper (allowing plural/singular)
        for word in kw.lower().split():
            assert word.rstrip("s") in text, kw
    assert any("neutrino" in k.lower() for k in kws)


def test_no_stopword_keywords_and_no_duplicates():
    kws = extract_keywords(TITLE, ABSTRACT, _vectorizer())
    stop = set(stopwords.words("english"))
    assert not any(k.lower() in stop for k in kws)
    assert len({k.lower() for k in kws}) == len(kws)


def test_different_papers_give_different_keywords():
    vec = _vectorizer()
    a = extract_keywords(TITLE, ABSTRACT, vec)
    b = extract_keywords(
        "Graph neural networks for molecule property prediction",
        "We train graph neural networks with message passing on molecular graphs to "
        "predict quantum chemical properties, outperforming fingerprint baselines.",
        vec,
    )
    assert set(a).isdisjoint(b)


def test_extraction_does_not_modify_the_vectorizer():
    path = BEST_VECTORIZER
    before = hashlib.md5(path.read_bytes()).hexdigest()
    vec = _vectorizer()
    idf_before = vec.idf_.copy()
    extract_keywords(TITLE, ABSTRACT, vec)
    assert (vec.idf_ == idf_before).all()
    assert hashlib.md5(path.read_bytes()).hexdigest() == before


def test_empty_content_returns_empty_list():
    assert extract_keywords("the and", "of to in a an", _vectorizer()) == []


def test_hyphenated_terms_are_found_in_the_vocabulary():
    kws = extract_keywords("A study", "The time-frequency representation is used.", _vectorizer())
    assert any("time-frequency" in k for k in kws)
