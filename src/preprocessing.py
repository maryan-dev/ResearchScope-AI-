r"""Step 1: clean the dataset and prepare the text in three ways.

raw_text          the original text, unchanged
letters_only      lowercase letters only, no stopwords, lemmatized
academic_markers  light cleaning that keeps formulas, numbers and symbols

Run from the project folder:  python src/preprocessing.py
"""
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Project paths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "dataset" / "raw"
PROCESSED_DATA = ROOT / "dataset" / "processed" / "research_papers_processed.csv"
REPORTS_DIR = ROOT / "artifacts" / "reports"

TARGET = "label"


# ----- Load and clean the dataset -----

def load_dataset():
    """Load the original CSV file. The file itself is never changed."""
    files = list(RAW_DIR.glob("*.csv"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one CSV file in {RAW_DIR}, found {len(files)}")

    # keep_default_na=False: a title such as "NA" is text, not a missing value
    df = pd.read_csv(files[0], keep_default_na=False)
    for column in ["title", "abstract", TARGET]:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")
    return df


def clean_dataset(df):
    """Remove rows that cannot be used. The text is not changed."""
    # Remove papers without a title, an abstract or a label
    for column in ["title", "abstract", TARGET]:
        df = df[df[column].str.strip() != ""]
    # Remove papers with the same title and abstract
    return df.drop_duplicates(subset=["title", "abstract"]).reset_index(drop=True)


# ----- Approach 1: Raw Text -----

def raw_text(text):
    """Keep the original text."""
    return text.strip()


# ----- Approach 2: Letters Only -----

lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=None)
def get_stopwords():
    """Load the English stopwords once."""
    return set(stopwords.words("english"))


@lru_cache(maxsize=200_000)
def lemmatize(word):
    """Return the dictionary form of a word: networks -> network."""
    return lemmatizer.lemmatize(word)


def letters_only(text):
    """Keep only lowercase words. Numbers, symbols and formulas are removed."""
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    words = word_tokenize(text, preserve_line=True)
    return " ".join(lemmatize(word) for word in words if word not in get_stopwords())


# ----- Approach 3: Academic Markers -----

# A link belongs to one paper only, so it is replaced by a marker.
# DOI and arXiv come first because they can also look like normal URLs.
ARCHIVE = r"(?:astro-ph|cond-mat|gr-qc|hep-(?:ex|lat|ph|th)|math-ph|math|nucl-(?:ex|th)|quant-ph)"
ARXIV_NUMBER = rf"(?:\d{{4}}\.\d{{4,5}}|{ARCHIVE}(?:\.[A-Z]{{2}})?/\d{{7}})(?:v\d+)?"
MARKERS = {
    "[DOI]": re.compile(
        r"(?:https?://(?:dx\.)?doi\.org/|\bdoi:?\s*)?\b10\.\d{4,9}/[^\s,;<>{}\"]*[^\s,;<>{}\".)\]]", re.I),
    # In "arXiv:1308.3655 [hep-ph]" the category is removed too, because it gives away the label
    "[ARXIV_ID]": re.compile(
        rf"(?:(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf)/|\barxiv\s*:?\s*){ARXIV_NUMBER}(?:\.pdf)?"
        rf"(?:\s*\[[a-z-]+(?:\.[a-z-]+)?\])?|\b{ARCHIVE}/\d{{7}}\b", re.I),
    "[URL]": re.compile(r"(?:https?://|\bwww\.)[^\s<>{}\"]*[^\s<>{}\".,;:)\]$]", re.I),
    "[EMAIL]": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b", re.I),
}

# Formulas are hidden before cleaning and put back afterwards, so they cannot be damaged
FORMULA = re.compile(
    r"(?<!\\)\$\$.+?(?<!\\)\$\$"      # $$ ... $$
    r"|(?<!\\)\$[^$]+?(?<!\\)\$"      # $ ... $
    r"|\\\(.+?\\\)|\\\[.+?\\\]"       # \( ... \) and \[ ... \]
    r"|\\[a-zA-Z]+(?:\{[^{}]*\})+"    # \frac{a}{b}
    r"|[\[(]\s*-?(?:\d[\d.]*|\w|∞)(?:\s*,\s*-?(?:\d[\d.]*|\w|∞))+\s*[\])]",  # [0, 1] and (x, y)
    re.S)
HIDDEN_FORMULA = re.compile("\ue000(\\d+)\ue001")  # characters that normal text never uses

NORMAL_WORD = re.compile(r"[A-Z]?[a-z]+(?:-[A-Z]?[a-z]+)*|A|I")
OPENING_QUOTES = re.compile(r"^(?:[\"“‘]|`+)(?=.)")
END_PUNCTUATION = re.compile(r"(?<=[^\s\\])(?:[.,;:?\"”]|'')+$")

# WordNet gives wrong answers for these words (physics -> physic)
DO_NOT_LEMMATIZE = {"physics", "species", "uses", "proves", "axes", "leaves"}


def clean_word(word):
    """Remove punctuation around a word. Lowercase and lemmatize normal words only."""
    word = END_PUNCTUATION.sub("", OPENING_QUOTES.sub("", word))
    if word in MARKERS:
        return word

    # Separate a bracket that belongs to the sentence: "(see" -> "( see".
    # Brackets inside a term, such as SU(2), stay where they are.
    if word[:1] in ("(", "[") and len(word) > 1:
        return word[0] + " " + clean_word(word[1:])
    if word[-1:] in (")", "]") and len(word) > 1 and "(" not in word and "[" not in word:
        return clean_word(word[:-1]) + " " + word[-1]

    # Names, units and symbols (BERT, GeV, x², 10⁻³) are not normal words: keep them
    if not NORMAL_WORD.fullmatch(word):
        return word

    word = word.lower()
    if len(word) <= 3 or "-" in word or word.endswith("ss") or word in DO_NOT_LEMMATIZE:
        return word
    return lemmatize(word)


def academic_markers(text):
    """Clean the text lightly and keep all mathematical and scientific content."""
    for marker, pattern in MARKERS.items():
        text = pattern.sub(f" {marker} ", text)

    # Hide every formula behind a number
    formulas = []

    def hide(match):
        formulas.append(" ".join(match.group().split()))
        return f"\ue000{len(formulas) - 1}\ue001"

    text = FORMULA.sub(hide, text)
    words = [clean_word(word) for word in text.split() if word not in (".", ",", ";")]

    # Put the formulas back
    return HIDDEN_FORMULA.sub(lambda match: formulas[int(match.group(1))], " ".join(words))


# ----- Used by training and prediction -----

APPROACHES = {
    "raw_text": raw_text,
    "letters_only": letters_only,
    "academic_markers": academic_markers,
}


def preprocess(title, abstract, approach):
    """Join title and abstract, then apply one of the three approaches."""
    return APPROACHES[approach](f"{title} {abstract}".strip())


# ----- Check that scientific information is kept -----

SCIENTIFIC_ITEMS = {
    "numbers": r"\d+(?:\.\d+)?",
    "percentages": r"\d+(?:\.\d+)?\s?\\?%",
    "LaTeX commands": r"\\[a-zA-Z]+",
    "math operators": r"[+=<>×÷≤≥√±≈−]",
    "abbreviations": r"\b[A-Z]{2,}\b",
}


def check_information(original_texts, processed_texts):
    """Count the scientific items before and after preprocessing."""
    counts = {name: [0, 0] for name in SCIENTIFIC_ITEMS}  # [before, after]
    for original, processed in zip(original_texts, processed_texts):
        # Links are replaced on purpose, so they are not counted
        processed = re.sub(r"\[(?:URL|EMAIL|DOI|ARXIV_ID)\]", " ", processed)
        for name, pattern in SCIENTIFIC_ITEMS.items():
            before = len(re.findall(pattern, original))
            after = len(re.findall(pattern, processed)) if before else 0
            counts[name][0] += before
            counts[name][1] += min(before, after)
    return counts


def remove_links(text):
    for pattern in MARKERS.values():
        text = pattern.sub(" ", text)
    return text


def main():
    original = load_dataset()
    df = clean_dataset(original)
    lines = ["PREPROCESSING REPORT", "",
             f"Papers before cleaning: {len(original)}",
             f"Papers after cleaning:  {len(df)}"]

    # Create the three text versions
    for approach in APPROACHES:
        df[approach] = [preprocess(t, a, approach) for t, a in zip(df["title"], df["abstract"])]
    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA, index=False, encoding="utf-8")

    # Describe each version
    texts_without_links = [remove_links(text) for text in df["raw_text"]]
    for approach in APPROACHES:
        words = df[approach].str.split()
        lines += ["", approach,
                  f"  average words:   {words.str.len().mean():.1f}",
                  f"  different words: {len(set().union(*words))}",
                  f"  empty texts:     {(words.str.len() == 0).sum()}"]
        for name, (before, after) in check_information(texts_without_links, df[approach]).items():
            lines.append(f"  {name} kept: {after} of {before} ({after / max(before, 1):.1%})")

    lines += ["", "Markers in academic_markers:"]
    for marker in MARKERS:
        lines.append(f"  {marker}: {df['academic_markers'].str.count(re.escape(marker)).sum()}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "preprocessing_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
