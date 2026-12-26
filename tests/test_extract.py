from file_reader import split_title_abstract
from tests.pdf_helper import make_pdf

PAPER_LINES = [
    "arXiv:2301.01234v1 [astro-ph.GA] 3 Jan 2023",
    "Star Formation Histories of Dwarf Galaxies",
    "in the Local Group",
    "Jane Doe, John Smith",
    "University of Somewhere, jane@uni.edu",
    "Abstract",
    "We measure star formation histories of twelve dwarf galaxies using deep Hubble",
    "imaging of resolved stellar populations. Most galaxies formed the bulk of their",
    "stars before reionization, consistent with cosmological simulations.",
    "1 Introduction",
    "Dwarf galaxies are the most common galaxies in the universe.",
]


def _upload(client, name, data, mime="application/pdf"):
    return client.post("/extract", files={"file": (name, data, mime)})


def test_extract_pdf_finds_title_and_abstract(client):
    r = _upload(client, "paper.pdf", make_pdf(PAPER_LINES))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["title"] == "Star Formation Histories of Dwarf Galaxies in the Local Group"
    assert body["abstract"].startswith("We measure star formation histories")
    assert body["abstract"].endswith("cosmological simulations.")
    assert "Introduction" not in body["abstract"]
    assert body["abstract_heading_found"] is True
    assert body["filename"] == "paper.pdf"


def test_extract_pdf_uses_metadata_title(client):
    r = _upload(client, "p.pdf", make_pdf(PAPER_LINES, title_meta="Dwarf Galaxy Star Formation"))
    assert r.json()["title"] == "Dwarf Galaxy Star Formation"


def test_extracted_text_can_be_classified(client):
    body = _upload(client, "paper.pdf", make_pdf(PAPER_LINES)).json()
    r = client.post("/predict", json={"title": body["title"], "abstract": body["abstract"]})
    assert r.status_code == 200
    assert r.json()["category"] == "astro-ph"


def test_extract_txt_without_heading(client):
    text = ("Quantum error correction with surface codes\n\n"
            "We demonstrate logical qubits encoded in a surface code on superconducting hardware.")
    body = _upload(client, "paper.txt", text.encode(), "text/plain").json()
    assert body["title"] == "Quantum error correction with surface codes"
    assert body["abstract"].startswith("We demonstrate logical qubits")
    assert body["abstract_heading_found"] is False


def test_extract_rejects_bad_files(client):
    assert _upload(client, "x.docx", b"PK\x03\x04", "application/octet-stream").status_code == 422
    assert _upload(client, "x.pdf", b"not a pdf at all", "application/pdf").status_code == 422
    assert _upload(client, "x.pdf", b"%PDF-1.4 broken", "application/pdf").status_code == 422
    assert _upload(client, "x.txt", b"", "text/plain").status_code == 422
    assert client.post("/extract").status_code == 422


def test_extract_rejects_large_files(client):
    big = b"%PDF-1.4\n" + b"0" * (10 * 1024 * 1024 + 10)
    assert _upload(client, "big.pdf", big).status_code == 413


def test_abstract_heading_variants():
    for head in ["ABSTRACT", "Abstract.", "Abstract—", "Abstract:"]:
        out = split_title_abstract(f"Some Paper Title Here\n{head} We study things.\nKeywords: x")
        assert out["abstract"] == "We study things.", head


def test_hyphenated_line_breaks_are_rejoined():
    out = split_title_abstract("A Title For Testing\nAbstract\nWe use convolu-\ntional networks.\nIntroduction")
    assert out["abstract"] == "We use convolutional networks."
