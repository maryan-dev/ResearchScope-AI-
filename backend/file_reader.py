"""Read the title and abstract from an uploaded paper (PDF, TXT or MD)."""
import io
import re

ALLOWED_FILES = (".pdf", ".txt", ".md")
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
TITLE_MAX, ABSTRACT_MAX = 500, 10_000

# The word "Abstract" at the start of a line
ABSTRACT_START = re.compile(r"(?im)^[ \t]*a\s?b\s?s\s?t\s?r\s?a\s?c\s?t\b[\s.:—–-]*")
# Headings that usually come after the abstract
ABSTRACT_END = re.compile(
    r"(?im)^[ \t]*(?:(?:\d+|[ivx]+)\.?\s*)?(?:introduction|keywords?|key\s*words|index\s+terms"
    r"|ccs\s+concepts|categories\s+and\s+subject|pacs|msc)\b")
# Lines at the top of a paper that are not the title
NOT_A_TITLE = re.compile(
    r"(?i)arxiv|https?://|www\.|@|preprint|journal|vol\.|proceedings|copyright")
# Useless titles stored inside some PDF files
BAD_PDF_TITLE = re.compile(r"(?i)^(untitled|microsoft word|document\d*|title|.*\.(docx?|tex|pdf))\b")
# A first line ending like this continues on the next line
UNFINISHED_TITLE = re.compile(
    r"(?i)\b(of|in|for|and|with|on|to|from|via|the|a|an|by|under|using)$|[:\-–]$")


class ExtractionError(ValueError):
    """Raised when a title and abstract cannot be read from a file."""


def join_lines(text):
    """Join words split at the end of a line and remove extra spaces."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return " ".join(text.split())


def guess_title(lines):
    """Return the first line that looks like a title."""
    for i, line in enumerate(lines[:15]):
        letters = sum(char.isalpha() for char in line)
        if not 2 <= len(line.split()) <= 30 or NOT_A_TITLE.search(line) or letters < 0.6 * len(line):
            continue

        # A long title can continue on the next line
        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        continues = next_line[:1].islower() or UNFINISHED_TITLE.search(line)
        looks_like_title = (1 <= len(next_line.split()) <= 12
                            and not ABSTRACT_START.match(next_line)
                            and not re.search(r"[@,]|\.$", next_line))
        return f"{line} {next_line}" if continues and looks_like_title else line
    return ""


def split_title_abstract(text, pdf_title=""):
    """Find the title and the abstract in the text of a paper."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ExtractionError("No readable text found in the file.")

    # Use the title stored in the PDF if it is a good one
    title = pdf_title.strip()
    if BAD_PDF_TITLE.match(title) or len(title.split()) < 2:
        title = guess_title(lines)

    start = ABSTRACT_START.search(text)
    if start:
        abstract = text[start.end():]
        end = ABSTRACT_END.search(abstract)
        abstract = abstract[:end.start()] if end else abstract[:3000]
    else:
        # No "Abstract" heading: use the text after the title
        title_lines = [i for i, line in enumerate(lines[:16]) if title and line in title]
        first = title_lines[-1] + 1 if title_lines else 0
        abstract = "\n".join(lines[first:])[:3000]

    abstract = join_lines(abstract)[:ABSTRACT_MAX]
    if not abstract:
        raise ExtractionError("Could not find an abstract in the file.")
    return {"title": join_lines(title)[:TITLE_MAX], "abstract": abstract,
            "abstract_heading_found": bool(start)}


def read_pdf(data):
    """Return the text of the first three pages and the title stored in the PDF."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        encrypted = reader.is_encrypted
        if not encrypted:
            text = "\n".join(page.extract_text() or "" for page in reader.pages[:3])
            title = str((reader.metadata and reader.metadata.title) or "")
    except Exception as error:  # damaged files can fail in many different ways
        raise ExtractionError("The PDF could not be read. Is the file damaged?") from error

    if encrypted:
        raise ExtractionError("This PDF is password-protected.")
    if len(text.strip()) < 20:
        raise ExtractionError("No text found in the PDF. Scanned (image-only) PDFs are not supported.")
    return text, title


def read_paper_file(filename, data):
    """Get the title and abstract from an uploaded file."""
    if not filename.lower().endswith(ALLOWED_FILES):
        raise ExtractionError("Unsupported file type. Upload a .pdf, .txt or .md file.")
    if not data:
        raise ExtractionError("The file is empty.")

    if filename.lower().endswith(".pdf"):
        if not data.startswith(b"%PDF"):
            raise ExtractionError("This file is not a valid PDF.")
        text, pdf_title = read_pdf(data)
    else:
        text, pdf_title = data.decode("utf-8", errors="replace"), ""

    return {"filename": filename, **split_title_abstract(text, pdf_title)}
