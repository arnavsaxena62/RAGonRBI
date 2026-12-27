"""Clean scraped RBI circular text files before chunking.

Usage:
    from cleaner import clean_file
    doc = clean_file("data/12764.txt")
    doc.text, doc.metadata

CLI:
    python cleaner.py input.txt [output.txt]
    python cleaner.py input_dir output_dir
"""

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CleanedDoc:
    text: str
    metadata: dict = field(default_factory=dict)


REF_RE = re.compile(r"^RBI/(?:[A-Za-z]+/)?\d{4}-\d{2,4}/\d+")
DATE_RE = re.compile(
    r"^(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2},\s*\d{4}$"
)
SALUTATION_RE = re.compile(
    r"^(?:(?:Dear\s+)?(?:Sir|Madam)(?:\s*/\s*(?:Dear\s+)?(?:Sir|Madam))?"
    r"(?:\s+Sir)?)\s*,?$",
    re.IGNORECASE,
)
SIGNOFF_RE = re.compile(r"^Yours\s+(?:faithfully|sincerely)\s*,?$", re.IGNORECASE)
DESIGNATION_RE = re.compile(
    r"(?:General Manager|Executive Director|Deputy Governor)(?:[\s-]*in[\s-]*Charge)?\s*\.?$",
    re.IGNORECASE,
)
ENCL_RE = re.compile(r"^Encl\s*[.:]", re.IGNORECASE)
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"\]\)]+")
# Lowercase roman numerals of 2+ chars, e.g. "ix", "xxviii"
ROMAN_LINE_RE = re.compile(r"^(?=[ivxl]{2,}$)(?:xl|l?x{0,3})(?:ix|iv|v?i{0,3})$")
OMITTED_ROMAN_RE = re.compile(r"(\[\*+\])\s*[ivxl]+\b")

# A line that equals any of these is cut (case and extra spaces ignored)
BLOCKLIST: list[str] = [
"RESERVE BANK OF INDIA",
"FOREIGN EXCHANGE DEPARTMENT",
"CENTRAL OFFICE"
]

HEADER_SEARCH_LINES = 40
SIGNOFF_SEARCH_LINES = 8


def _normalise(raw: str) -> list[str]:
    raw = raw.replace("\ufeff", "").replace("\u200b", "").replace("\xa0", " ")
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _strip_header(lines: list[str], metadata: dict) -> list[str]:
    """Drop the letterhead, keeping reference number and date as metadata."""
    head = lines[:HEADER_SEARCH_LINES]

    for line in head:
        if "reference" not in metadata and REF_RE.match(line):
            metadata["reference"] = line
        if "date" not in metadata and DATE_RE.match(line):
            metadata["date"] = line

    # Only cut if this really looks like a circular
    if "reference" not in metadata:
        return lines

    for i, line in enumerate(head):
        if SALUTATION_RE.match(line):
            return lines[i + 1:]
    return lines


def _strip_signoffs(lines: list[str]) -> list[str]:
    """Remove signature blocks only. Anything after them (annexes) is kept."""
    out = []
    i = 0
    while i < len(lines):
        if SIGNOFF_RE.match(lines[i]):
            window = lines[i + 1:i + 1 + SIGNOFF_SEARCH_LINES]
            end = next(
                (j for j, l in enumerate(window) if DESIGNATION_RE.search(l)), None
            )
            if end is not None:
                i += end + 2
                if i < len(lines) and ENCL_RE.match(lines[i]):
                    i += 1
                continue
        out.append(lines[i])
        i += 1
    return out


def _strip_urls(line: str, found: list[str]) -> str:
    def take(match):
        url = match.group(0)
        trimmed = url.rstrip(".,;:")
        found.append(trimmed)
        return url[len(trimmed):]

    if not URL_RE.search(line):
        return line
    line = URL_RE.sub(take, line)
    line = re.sub(r"\(\s*\)|\[\s*\]|<\s*>", "", line)
    line = re.sub(r"\s+([.,;:])", r"\1", line).strip()
    return "" if re.fullmatch(r"[\W_]*", line) else line


def _format_columns(line: str) -> str:
    """Turn space aligned table rows into pipe separated rows."""
    cells = re.split(r"\t+|\s{2,}", line)
    if len(cells) >= 3:
        return " | ".join(cells)
    return " ".join(cells)


def _key(line: str) -> str:
    return " ".join(line.split()).casefold()


def clean_text(raw: str, blocklist: list[str] | None = None) -> CleanedDoc:
    blocked = {_key(s) for s in (BLOCKLIST if blocklist is None else blocklist)}
    metadata: dict = {}
    lines = _normalise(raw)
    lines = _strip_header(lines, metadata)
    lines = _strip_signoffs(lines)

    urls: list[str] = []
    out = []
    for line in lines:
        if _key(line) in blocked or ROMAN_LINE_RE.match(line):
            continue
        line = OMITTED_ROMAN_RE.sub(r"\1", line)
        line = _strip_urls(line, urls)
        if line:
            out.append(_format_columns(line))

    metadata["urls"] = list(dict.fromkeys(urls))
    return CleanedDoc(text="\n".join(out), metadata=metadata)


def clean_file(path: str | Path, blocklist: list[str] | None = None) -> CleanedDoc:
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    doc = clean_text(raw, blocklist)
    doc.metadata["source"] = path.name
    return doc


def clean_directory(
    in_dir: str | Path,
    out_dir: str | Path,
    pattern: str = "*.txt",
    blocklist: list[str] | None = None,
) -> dict[str, CleanedDoc]:
    """Clean every matching file in in_dir and write the results to out_dir.

    Returns {filename: CleanedDoc}. Files that fail are reported and skipped.
    """
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    if not in_dir.is_dir():
        raise NotADirectoryError(in_dir)
    if in_dir.resolve() == out_dir.resolve():
        raise ValueError("out_dir must differ from in_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = {}
    for path in sorted(in_dir.glob(pattern)):
        if not path.is_file():
            continue
        try:
            doc = clean_file(path, blocklist)
            (out_dir / path.name).write_text(doc.text + "\n", encoding="utf-8")
        except OSError as e:
            print(f"skipped {path.name}: {e}", file=sys.stderr)
            continue
        docs[path.name] = doc
    return docs


def main() -> None:
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python cleaner.py input [output]")

    if Path(sys.argv[1]).is_dir():
        if len(sys.argv) != 3:
            sys.exit("usage: python cleaner.py input_dir output_dir")
        docs = clean_directory(sys.argv[1], sys.argv[2])
        print(f"cleaned {len(docs)} files into {sys.argv[2]}")
        return

    doc = clean_file(sys.argv[1])
    if len(sys.argv) == 3:
        Path(sys.argv[2]).write_text(doc.text + "\n", encoding="utf-8")
        print(doc.metadata)
    else:
        print(doc.text)


if __name__ == "__main__":
    main()