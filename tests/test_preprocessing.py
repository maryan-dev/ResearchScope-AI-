"""Tests for data cleaning and the three preprocessing approaches."""
import pandas as pd
import pytest

from preprocessing import (APPROACHES, PROCESSED_DATA, academic_markers, clean_dataset, letters_only,
                           load_dataset, preprocess, raw_text)


def test_raw_text_is_not_changed():
    assert raw_text("A  Title Win $500\nNOW!!!") == "A  Title Win $500\nNOW!!!"


def test_letters_only():
    assert letters_only("The 3 networks are NOT trained: x² = 4") == "network trained x"


# These expressions must survive exactly as they were written
@pytest.mark.parametrize("expression", [
    "$E = mc^2$", r"\frac{a}{b}", r"$\frac{a}{b} + \sqrt{x_{i}}$", "$$x = y$$", r"\(a + b\)", r"\alpha",
    "α", "β", "γ", "λ", "θ", "Δ", "σ ≤ 2", "a + b − c", "a × b ÷ c", "x ≥ √2", "x₁", "x²", "10⁻³",
    "p < 0.05", "R² = 0.9", "95%", "43.7 GHz", "10^{-3}", "3e-4", "1,000", "[0, 1]", "(x, y)",
    "SU(2)", "SO(10)", "BERT", "mRNA", "GeV", "tf-idf", r"$\Lambda$CDM", "$p$-adic",
])
def test_academic_markers_keeps_science(expression):
    for sentence in ("we use {} here", "we use {}.", "we use {}, and more", "we use {}"):
        assert f"we use {expression}" in academic_markers(sentence.format(expression))


@pytest.mark.parametrize("text, expected", [
    ("see https://github.com/a/b.", "see [URL]"),
    ("mail x@y.edu", "mail [EMAIL]"),
    ("doi:10.1103/PhysRevD.1, https://doi.org/10.1038/x", "[DOI] [DOI]"),
    ("arXiv:1308.3655 [hep-ph], hep-th/0309149", "[ARXIV_ID] [ARXIV_ID]"),
    ("https://arxiv.org/abs/1702.03284v2", "[ARXIV_ID]"),
    ("The Networks use   physics", "the network use physics"),
    ("(see Eq. 3) and Fig. 2", "( see eq 3 ) and fig 2"),
])
def test_academic_markers_rules(text, expected):
    assert academic_markers(text) == expected


def test_empty_text():
    assert all(preprocess("", "", approach) == "" for approach in APPROACHES)


def test_cleaning_removes_only_bad_rows():
    df = pd.DataFrame([["A", "Text $x^2$", "cs"], ["A", "Text $x^2$", "cs"], ["", "No title", "cs"],
                       ["No abstract", " ", "cs"], ["No label", "Text", ""]],
                      columns=["title", "abstract", "label"])
    assert clean_dataset(df)["abstract"].tolist() == ["Text $x^2$"]
    assert len(df) == 5  # the input is not changed


def test_processed_dataset_matches_the_raw_dataset():
    # The raw file has no bad rows, so all papers must be there, unchanged
    processed = pd.read_csv(PROCESSED_DATA, keep_default_na=False)
    pd.testing.assert_frame_equal(processed[["title", "abstract", "label"]], load_dataset())


def test_stored_text_matches_preprocess():
    """Training text and prediction text must be created in the same way."""
    papers = pd.read_csv(PROCESSED_DATA, keep_default_na=False).sample(300, random_state=0)
    for _, paper in papers.iterrows():
        for approach in APPROACHES:
            assert paper[approach] == preprocess(paper["title"], paper["abstract"], approach)
