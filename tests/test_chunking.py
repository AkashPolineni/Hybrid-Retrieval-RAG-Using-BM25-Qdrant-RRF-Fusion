from app.core.chunking import chunk_section


def _para(word: str, n: int) -> str:
    return " ".join(f"{word} sentence number {i} here." for i in range(n))


def test_every_chunk_of_a_split_paragraph_keeps_its_refs():
    # One paragraph citing b1, long enough to span several chunks. The refs
    # used to be attached only after the last sentence, so all chunks but the
    # final one lost them.
    chunks = chunk_section("Intro", [_para("Alpha", 12)], [["b1"]], 120, 30)
    assert len(chunks) > 2
    assert all(refs == ["b1"] for _, refs in chunks)


def test_refs_follow_their_own_text_across_paragraphs():
    chunks = chunk_section(
        "Intro", [_para("Alpha", 6), _para("Beta", 6)], [["b1"], ["b2"]], 120, 30
    )
    for text, refs in chunks:
        assert ("b1" in refs) == ("Alpha" in text)
        assert ("b2" in refs) == ("Beta" in text)


def test_chunks_never_exceed_the_size_limit_or_lose_words():
    words = [f"w{i}" for i in range(500)]
    table_like = " ".join(words)  # no punctuation: one giant "sentence"
    chunks = chunk_section("Table", ["Short lead-in.", table_like], [[], []], 200, 50)
    assert all(len(text) <= 200 for text, _ in chunks)
    seen = {w for text, _ in chunks for w in text.split()}
    assert set(words) <= seen


def test_consecutive_chunks_overlap():
    chunks = chunk_section("Intro", [_para("Alpha", 12)], [[]], 120, 30)
    for (previous, _), (following, _) in zip(chunks, chunks[1:], strict=False):
        first_sentence = following.split(".")[0]
        assert first_sentence in previous
