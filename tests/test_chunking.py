import pytest
from pydantic import ValidationError

from app.ingestion.chunking import ChunkSettings, fixed_size_chunks, paragraph_chunks


@pytest.mark.parametrize(
    ("text", "size", "overlap", "expected"),
    [
        ("", 4, 1, []),
        ("   \n", 2, 0, []),
        ("abc", 4, 1, ["abc"]),
        ("abcdef", 4, 2, ["abcd", "cdef"]),
        ("abcdefg", 4, 2, ["abcd", "cdef", "efg"]),
        ("abcde", 3, 2, ["abc", "bcd", "cde"]),
        ("x  ü🌱", 2, 0, ["x ", " ü", "🌱"]),
        ("ab    cd", 2, 0, ["ab", "cd"]),
    ],
)
def test_character_windows(text: str, size: int, overlap: int, expected: list[str]):
    assert (
        fixed_size_chunks(text, ChunkSettings(chunk_size=size, overlap=overlap))
        == expected
    )


@pytest.mark.parametrize(
    ("size", "overlap"), [(0, 0), (-1, 0), (4, -1), (4, 4), (4, 5)]
)
def test_invalid_chunk_settings(size: int, overlap: int):
    with pytest.raises(ValidationError):
        ChunkSettings(chunk_size=size, overlap=overlap)


@pytest.mark.parametrize(
    ("text", "size", "overlap", "expected"),
    [
        (" \n\t\n ", 4, 1, []),
        ("ab\ncd", 5, 1, ["ab\ncd"]),
        ("ab\r\n \t\r\n\r\ncd\n\nef", 6, 1, ["ab\n\ncd", "ef"]),
        ("ab\n\ncd", 5, 0, ["ab", "cd"]),
        ("aa\n\nabcdefgh\n\nbb\n\nc", 5, 2, ["aa", "abcde", "defgh", "bb\n\nc"]),
        ("abcde\n\nfghij", 3, 0, ["abc", "de", "fgh", "ij"]),
    ],
)
def test_paragraph_chunks(text: str, size: int, overlap: int, expected: list[str]):
    settings = ChunkSettings(chunk_size=size, overlap=overlap)
    assert paragraph_chunks(text, settings) == expected
