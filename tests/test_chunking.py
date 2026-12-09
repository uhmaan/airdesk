import pytest

from app.chunking import (
    chunk_markdown,
    clean_text,
    content_hash,
    count_tokens,
    extract_title,
)

DOC = """# Checked baggage

Intro paragraph about bags.

## Extra bags

You can add extra bags.

| When | Price |
|---|---|
| Online | QAR 220 |
| Airport | QAR 290 |

## Size limits

### Wheels

Wheels count towards the size.
"""


# ---------------------------------------------------------------- cleaning


def test_clean_text_normalises_line_endings_bom_and_spacing():
    raw = "﻿# Title  \r\n\r\n\r\n\r\nBody text\t\r\n"
    assert clean_text(raw) == "# Title\n\nBody text\n"


def test_same_content_with_crlf_and_lf_has_the_same_hash():
    lf = "# Title\n\nSome policy text.\n"
    crlf = lf.replace("\n", "\r\n")
    assert content_hash(clean_text(lf)) == content_hash(clean_text(crlf))


def test_changed_content_changes_the_hash():
    assert content_hash(clean_text("# A\n\nQAR 220\n")) != content_hash(
        clean_text("# A\n\nQAR 255\n")
    )


def test_clean_text_of_blank_input_is_empty():
    assert clean_text("  \r\n\n ") == ""


def test_extract_title_uses_first_h1_or_fallback():
    assert extract_title(clean_text(DOC), "x.md") == "Checked baggage"
    assert extract_title("## Only a subheading\n", "x.md") == "x.md"


# ---------------------------------------------------------------- sections


def test_each_section_becomes_its_own_chunk_with_a_breadcrumb():
    chunks = chunk_markdown(clean_text(DOC))

    assert [c.heading for c in chunks] == [
        "Checked baggage",
        "Checked baggage > Extra bags",
        "Checked baggage > Size limits > Wheels",
    ]
    for chunk in chunks:
        assert chunk.text.startswith(chunk.heading + "\n\n")


def test_heading_without_body_produces_no_chunk():
    # "Size limits" has only a subheading under it, so no chunk of its own.
    headings = [c.heading for c in chunk_markdown(clean_text(DOC))]
    assert "Checked baggage > Size limits" not in headings


def test_indexes_are_sequential_from_zero():
    chunks = chunk_markdown(clean_text(DOC))
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_token_count_matches_the_chunk_text():
    for chunk in chunk_markdown(clean_text(DOC)):
        assert chunk.token_count == count_tokens(chunk.text)


def test_small_table_stays_whole_in_one_chunk():
    chunks = chunk_markdown(clean_text(DOC))
    extra = next(c for c in chunks if c.heading.endswith("Extra bags"))
    assert "| Online | QAR 220 |" in extra.text
    assert "| Airport | QAR 290 |" in extra.text


# ---------------------------------------------------------------- sizes and overlap


def _long_section(paragraphs: int) -> str:
    body = "\n\n".join(
        f"Paragraph {i}: the airline allows one cabin bag of up to seven kilograms per "
        f"passenger on every flight, and this sentence is here to add length number {i}."
        for i in range(paragraphs)
    )
    return f"# Policy\n\n## Long section\n\n{body}\n"


def test_no_chunk_exceeds_max_tokens():
    chunks = chunk_markdown(clean_text(_long_section(30)), max_tokens=120, overlap_tokens=30)
    assert len(chunks) > 1
    assert all(c.token_count <= 120 for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = chunk_markdown(clean_text(_long_section(30)), max_tokens=120, overlap_tokens=40)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        last_paragraph = previous.text.split("\n\n")[-1]
        assert last_paragraph in current.text


def test_zero_overlap_means_no_repeated_paragraphs():
    chunks = chunk_markdown(clean_text(_long_section(30)), max_tokens=120, overlap_tokens=0)
    paragraphs = [p for c in chunks for p in c.text.split("\n\n")[1:]]
    assert len(paragraphs) == len(set(paragraphs)) == 30


def test_no_text_is_lost():
    doc = clean_text(_long_section(30))
    chunks = chunk_markdown(doc, max_tokens=120, overlap_tokens=30)
    joined = "\n".join(c.text for c in chunks)
    for i in range(30):
        assert f"Paragraph {i}:" in joined


def test_single_paragraph_longer_than_limit_is_split_by_sentences():
    long_paragraph = " ".join(f"Sentence number {i} about refunds." for i in range(80))
    chunks = chunk_markdown(clean_text(f"# Refunds\n\n{long_paragraph}\n"), max_tokens=100)
    assert len(chunks) > 1
    assert all(c.token_count <= 100 for c in chunks)
    assert "Sentence number 79 about refunds." in chunks[-1].text


def test_large_table_is_split_by_rows_with_the_header_repeated():
    rows = "\n".join(f"| Route {i} | QAR {100 + i} |" for i in range(60))
    doc = f"# Fees\n\n| Route | Fee |\n|---|---|\n{rows}\n"
    chunks = chunk_markdown(clean_text(doc), max_tokens=150, overlap_tokens=0)

    assert len(chunks) > 1
    for chunk in chunks:
        assert "| Route | Fee |\n|---|---|" in chunk.text
        assert chunk.token_count <= 150


def test_unbroken_text_longer_than_limit_is_cut_by_tokens():
    doc = "# Odd\n\n" + "x" * 3000 + "\n"
    chunks = chunk_markdown(clean_text(doc), max_tokens=100, overlap_tokens=0)
    assert len(chunks) > 1
    assert all(c.token_count <= 100 for c in chunks)


# ---------------------------------------------------------------- edge cases


def test_empty_document_gives_no_chunks():
    assert chunk_markdown(clean_text("")) == []


def test_title_only_document_gives_no_chunks():
    assert chunk_markdown(clean_text("# Just a title\n")) == []


def test_text_without_headings_is_one_document_section():
    chunks = chunk_markdown(clean_text("Plain text with no headings.\n"))
    assert len(chunks) == 1
    assert chunks[0].heading == "Document"


def test_chunking_is_deterministic():
    doc = clean_text(_long_section(20))
    assert chunk_markdown(doc, 120, 30) == chunk_markdown(doc, 120, 30)


def test_overlap_must_be_smaller_than_max_tokens():
    with pytest.raises(ValueError):
        chunk_markdown(clean_text(DOC), max_tokens=100, overlap_tokens=100)
