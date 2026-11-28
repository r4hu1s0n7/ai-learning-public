"""Loading and chunking a real PDF for RAG: page breaks and mixed content.

Steps :
    1. load      own pypdf loader (langchain-community PyPDFLoader is deprecated)
    2. clean     running header + page numbers, found by position and frequency
    3. stitch    one continuous text + page_starts offset index
    4. units     "UNIT - I" headings + unit_starts offset index
    5. repair    '#' comments the PDF wrapped onto a second line
    6. naive     the tutorial baseline, for comparison
    7. segment   prose / code blocks via a small state machine
    8. chunk     route each block to its own splitter, attach pages + unit

Usage:  python rag_pdf_pipeline.py python_notes.pdf
Needs:  pip install pypdf langchain-core langchain-text-splitters
Typed:  passes Pyright with typeCheckingMode "standard".
"""
from __future__ import annotations

import ast
import keyword
import re
import sys
import textwrap
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from pypdf import PdfReader

SKIP_PAGES = 5          # cover, syllabus, outcomes, index: metadata, not knowledge
CHUNK_SIZE = 1000
PROSE_OVERLAP = 200


# ============================================================ 1. load

def load_pdf(path: str, start_page: int = 0) -> Iterator[Document]:
    """Lazily yield one Document per page. Pages before start_page are never extracted."""
    reader = PdfReader(path)
    total = len(reader.pages)
    for i in range(start_page, total):
        yield Document(
            # rstrip, not strip: strip() would also eat the indentation of a page
            # that starts in the middle of a code block
            page_content=reader.pages[i].extract_text().rstrip(),
            metadata={"source": path, "page": i,
                      "page_label": reader.page_labels[i], "total_pages": total},
        )


# ============================================================ 2. clean

ZONE = 2            # look only at the first/last 2 non-blank lines of each page
THRESHOLD = 0.6     # boilerplate = in that zone on >= 60% of pages
PAGE_NUM = re.compile(r"\d{1,3}")


def norm(line: str) -> str:
    return " ".join(line.split())


def zone_lines(text: str) -> list[str]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[:ZONE] + lines[-ZONE:]


def find_boilerplate(docs: list[Document]) -> set[str]:
    """Lines sitting at the top/bottom of most pages. Position matters: 'Output:'
    appears on 53% of pages too, but in the body, and it is content."""
    counts: Counter[str] = Counter()
    for d in docs:
        counts.update({norm(ln) for ln in zone_lines(d.page_content)})   # once per page
    return {line for line, n in counts.items() if n / len(docs) >= THRESHOLD}


def clean_page(doc: Document, boilerplate: set[str]) -> Document:
    lines = doc.page_content.splitlines()
    nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
    zone = set(nonblank[:ZONE] + nonblank[-ZONE:])
    kept: list[str] = []
    for i, line in enumerate(lines):
        if i in zone and norm(line) in boilerplate:
            continue
        if i in zone and PAGE_NUM.fullmatch(line.strip()):
            doc.metadata["printed_page"] = int(line.strip())    # metadata, not text
            continue
        kept.append(line)
    while kept and not kept[0].strip():     # drop whitespace-only edge lines,
        kept.pop(0)                          # never the indentation of a real line
    while kept and not kept[-1].strip():
        kept.pop()
    doc.page_content = "\n".join(kept)
    return doc


# ============================================================ 3. stitch

PAGE_JOIN = "\n"    # NOT "\n\n": that would make every page break a paragraph
                    # boundary, i.e. a preferred cut point for the splitter

PageMeta = dict[str, Any]


def stitch(docs: list[Document]) -> tuple[str, list[int], list[PageMeta]]:
    """(full_text, page_starts, page_meta); page_starts[k] = offset of page k."""
    parts: list[str] = []
    page_starts: list[int] = []
    page_meta: list[PageMeta] = []
    offset = 0
    for d in docs:
        page_starts.append(offset)
        page_meta.append(d.metadata)
        parts.append(d.page_content)
        offset += len(d.page_content) + len(PAGE_JOIN)
    return PAGE_JOIN.join(parts), page_starts, page_meta


def span(starts: list[int], start: int, end: int) -> range:
    """Indexes of the sections (pages, units) that full_text[start:end] touches."""
    first = bisect_right(starts, start) - 1
    last = bisect_right(starts, max(start, end - 1)) - 1
    return range(max(first, 0), last + 1)


# ============================================================ 4. units

# a whole line that is only "UNIT <dash> <roman>"; the PDF uses an en dash (U+2013)
UNIT_RE = re.compile(r"^[ \t]*UNIT[ \t]*[-–—]?[ \t]*([IVX]+)[ \t]*$", re.M)


@dataclass(frozen=True)
class Unit:
    start: int
    name: str
    title: str


def find_units(text: str) -> list[Unit]:
    units: list[Unit] = []
    for m in UNIT_RE.finditer(text):
        rest = text[m.end():].lstrip()
        title = " ".join(rest.split("\n", 1)[0].split())   # next non-blank line
        units.append(Unit(m.start(), m.group(1), title))
    return units


# ============================================================ 5. repair

WRAP_MIN_LEN = 70   # wraps happen at the right margin (p95 line length is 89)


@dataclass(frozen=True)
class WrapRepair:
    offset: int
    joined: str


def looks_like_code(line: str) -> bool:
    s = line.strip()
    if s.startswith(">>>"):
        return True
    if keyword.iskeyword(s.split(maxsplit=1)[0].rstrip(":(")):
        return True
    return parses(s)


def repair_wraps(text: str) -> tuple[str, list[WrapRepair]]:
    """Join a long '#' line with a following line that is prose, not code.
    '\\n' -> ' ' keeps the text the same length, so every offset stays valid."""
    chars = list(text)
    repairs: list[WrapRepair] = []
    lines = text.split("\n")
    pos = 0
    for cur, nxt in zip(lines, lines[1:]):
        newline_at = pos + len(cur)
        if (cur.lstrip().startswith("#") and len(cur.rstrip()) >= WRAP_MIN_LEN
                and nxt.strip() and not nxt.lstrip().startswith("#")
                and not looks_like_code(nxt)):
            chars[newline_at] = " "
            repairs.append(WrapRepair(newline_at, nxt.strip()))
        pos = newline_at + 1
    return "".join(chars), repairs


# ============================================================ 6. naive baseline

def naive_chunks(path: str) -> list[Document]:
    """The tutorial way: split every page on its own. No cleaning, no stitching."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=PROSE_OVERLAP)
    return splitter.split_documents(list(load_pdf(path, start_page=SKIP_PAGES)))


# ============================================================ 7. segment

Kind = Literal["code", "prose"]


class State(Enum):
    PROSE = "prose"
    CODE = "code"
    OUTPUT = "output"     # after "Output:"
    REPL = "repl"         # ">>>" sessions and what they print


@dataclass(frozen=True)
class Block:
    kind: Kind
    start: int
    end: int


CODE_CHARS = set("=()[]{}:")
VALUE_KEYWORDS = {"True", "False", "None"}    # keywords that start English sentences


def parses(s: str) -> bool:
    try:
        ast.parse(s)
        return True
    except SyntaxError:
        return False


def first_word_is_keyword(s: str) -> bool:
    words = s.split(maxsplit=1)
    if not words:
        return False
    w = words[0].rstrip(":(")
    return keyword.iskeyword(w) and w not in VALUE_KEYWORDS


def is_sentence(s: str) -> bool:
    """6+ mostly alphabetic words that are not valid Python."""
    words = s.split()
    if len(words) < 6 or parses(s):
        return False
    alpha = sum(w.strip(".,;:()'\"").isalpha() for w in words)
    return alpha / len(words) >= 0.7


def is_code_line(line: str) -> bool:
    s = line.strip()
    if len(line) - len(line.lstrip()) >= 2 and not is_sentence(s):
        return True                    # indented 2+ (1 space is PDF noise)
    if s.startswith("#"):
        return True
    if is_sentence(s):
        return False                   # "if they are equal and ..." is prose
    if first_word_is_keyword(s) and (CODE_CHARS & set(s) or parses(s)):
        return True                    # "import x", "else:"; not "in another string"
    if not CODE_CHARS & set(s):
        return False                   # "Lists", "True", "7" parse but aren't code alone
    return parses(s)


def ends_results(s: str, after_blank: bool) -> bool:
    """Page seams have no blank line, so a heading or sentence must end Output/REPL too."""
    return (after_blank or s.startswith("#") or first_word_is_keyword(s)
            or bool(UNIT_RE.match(s)) or is_sentence(s))


def next_state(line: str, state: State, after_blank: bool) -> State:
    s = line.strip()
    if s.startswith(">>>") or s.startswith("..."):
        return State.REPL
    if s.rstrip(" :").lower() == "output":
        return State.OUTPUT
    if UNIT_RE.match(s):
        return State.PROSE
    if state in (State.OUTPUT, State.REPL) and not ends_results(s, after_blank):
        return state
    return State.CODE if is_code_line(line) else State.PROSE


def segment(text: str) -> list[Block]:
    blocks: list[Block] = []
    state = State.PROSE
    block_kind: Kind | None = None
    block_start = last_end = pos = 0
    after_blank = False

    def close() -> None:
        if block_kind is not None:
            blocks.append(Block(block_kind, block_start, last_end))

    for line in text.split("\n"):
        line_end = pos + len(line)
        if not line.strip():
            after_blank = True
        else:
            prev = state
            state = next_state(line, state, after_blank)
            kind: Kind = "prose" if state is State.PROSE else "code"
            new_example = state is State.CODE and prev in (State.OUTPUT, State.REPL)
            if kind != block_kind or new_example:
                close()
                block_kind, block_start = kind, pos
            last_end = line_end
            after_blank = False
        pos = line_end + 1
    close()
    return blocks


# ============================================================ 8. chunk

LEAD_IN_MAX = 120   # "Example:", "Syntax:" ... glued onto the code below


@dataclass
class DocIndex:
    """Offset indexes that turn a chunk's position into a citation."""
    source: str
    page_starts: list[int] = field(default_factory=list[int])
    page_labels: list[str] = field(default_factory=list[str])
    printed_pages: list[int] = field(default_factory=list[int])
    units: list[Unit] = field(default_factory=list[Unit])

    def add_page(self, start: int, meta: PageMeta) -> None:
        self.page_starts.append(start)
        self.page_labels.append(str(meta["page_label"]))
        self.printed_pages.append(int(meta.get("printed_page", -1)))


def attach_lead_ins(text: str, blocks: list[Block]) -> list[Block]:
    out: list[Block] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        if (b.kind == "prose" and nxt is not None and nxt.kind == "code"
                and len(text[b.start:b.end].strip()) <= LEAD_IN_MAX):
            out.append(Block("code", b.start, nxt.end))
            i += 2
        else:
            out.append(b)
            i += 1
    return out


def make_splitters() -> dict[Kind, RecursiveCharacterTextSplitter]:
    return {
        "prose": RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=PROSE_OVERLAP, add_start_index=True),
        # overlap 0: cuts land on def/class/blank lines, so there is nothing to patch;
        # strip_whitespace=False: keep indentation when a chunk starts inside a block
        "code": RecursiveCharacterTextSplitter.from_language(
            Language.PYTHON, chunk_size=CHUNK_SIZE, chunk_overlap=0,
            add_start_index=True, strip_whitespace=False),
    }


def chunk(text: str, blocks: list[Block], idx: DocIndex, base: int = 0) -> list[Document]:
    """Chunk text (a whole document, or a slice of it starting at global offset base)."""
    splitters = make_splitters()
    unit_starts = [u.start for u in idx.units]
    out: list[Document] = []
    for b in attach_lead_ins(text, blocks):
        for piece in splitters[b.kind].split_documents([Document(page_content=text[b.start:b.end])]):
            if not piece.page_content.strip():
                continue
            start = base + b.start + int(piece.metadata["start_index"])   # -> global offset
            end = start + len(piece.page_content)
            pages = span(idx.page_starts, start, end)
            units = span(unit_starts, start, end) if unit_starts else range(0)
            unit = idx.units[units[0]] if units and start >= unit_starts[0] else None
            out.append(Document(
                page_content=piece.page_content,
                metadata={
                    "source": idx.source, "kind": b.kind, "start": start, "end": end,
                    "pages": [idx.page_labels[k] for k in pages],
                    "printed_pages": [idx.printed_pages[k] for k in pages],
                    "unit": unit.name if unit else None,
                    "unit_title": unit.title if unit else None,
                },
            ))
    return out


def run_pipeline(path: str) -> tuple[str, list[Document], list[WrapRepair]]:
    """Steps 1-8 in memory. Returns (full_text, chunks, repairs)."""
    docs = list(load_pdf(path, start_page=SKIP_PAGES))
    boilerplate = find_boilerplate(docs)
    docs = [clean_page(d, boilerplate) for d in docs]
    full, page_starts, page_meta = stitch(docs)
    full, repairs = repair_wraps(full)
    idx = DocIndex(source=path, units=find_units(full))
    for start, meta in zip(page_starts, page_meta):
        idx.add_page(start, meta)
    return full, chunk(full, segment(full), idx), repairs


# ============================================================ verification

HEADER = "PYTHON PROGRAMMING"


def first_body_line(text: str) -> str:
    return next((ln for ln in text.split("\n") if ln.strip()
                 and not ln.strip().startswith(HEADER) and not ln.strip().isdigit()), "")


def starts_mid_block(text: str) -> bool:
    line = first_body_line(text)
    return len(line) - len(line.lstrip()) >= 2


def script_part(text: str) -> str | None:
    """Plain-Python part of a code chunk: skip lead-in, stop at 'Output:'. None for REPL."""
    lines = text.split("\n")
    if any(ln.lstrip().startswith(">>>") for ln in lines):
        return None
    out: list[str] = []
    started = False
    for line in lines:
        if line.strip().rstrip(" :").lower() == "output":
            break
        if not started and line.strip() and not is_code_line(line):
            continue
        started = started or bool(line.strip())
        out.append(line)
    return "\n".join(out) if started else None


def parse_error(src: str) -> str | None:
    try:
        ast.parse(textwrap.dedent(src))
        return None
    except SyntaxError as e:
        return f"line {e.lineno}: {e.msg}"


def main(path: str) -> None:
    naive = naive_chunks(path)
    full, chunks, repairs = run_pipeline(path)

    print(f"{'':40}{'naive':>8}{'fixed':>8}")
    rows: list[tuple[str, int, int]] = [
        ("chunks", len(naive), len(chunks)),
        ("chunks containing the running header",
         sum(HEADER in c.page_content for c in naive), sum(HEADER in c.page_content for c in chunks)),
        ("chunks starting mid-block (indented 2+)",
         sum(starts_mid_block(c.page_content) for c in naive),
         sum(starts_mid_block(c.page_content) for c in chunks)),
        ("chunks spanning 2+ pages", 0, sum(len(c.metadata["pages"]) > 1 for c in chunks)),
    ]
    for label, a, b in rows:
        print(f"{label:40}{a:>8}{b:>8}")

    exact = all(full[c.metadata["start"]:c.metadata["end"]] == c.page_content for c in chunks)
    scripts = [s for c in chunks if c.metadata["kind"] == "code"
               and (s := script_part(c.page_content)) is not None]
    ok = sum(parse_error(s) is None for s in scripts)
    print(f"\noffsets exact for every chunk: {exact}")
    print(f"wrapped comments repaired: {len(repairs)}")
    print(f"plain-script code chunks that parse: {ok}/{len(scripts)} ({ok / len(scripts):.0%})")

    target = next(c for c in chunks if "def result(a):" in c.page_content)
    print("\n--- the page 38/39 chunk ---")
    print({k: target.metadata[k] for k in ("kind", "pages", "printed_pages", "unit")})
    print(target.page_content)


if __name__ == "__main__":
    main("res//PYTHON PROGRAMMING NOTES.pdf")
