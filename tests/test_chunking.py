import pytest
from pydantic import ValidationError

from app.chunking import ChunkSettings, fixed_size_chunks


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
