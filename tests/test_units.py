import pytest

from engine.units import parse_length

CASES = [
    # formats listed in SPEC.md
    ("5'6\"", 66.0),
    ("5' 6 1/2\"", 66.5),
    ("66\"", 66.0),
    ("5.5'", 66.0),
    ("66", 66.0),          # bare number means inches
    # close variants of the same formats
    ("5'", 60.0),
    ("5'6", 66.0),
    ("5' 6\"", 66.0),
    ("5'-6\"", 66.0),
    ("5' - 6 1/2\"", 66.5),
    ("6 1/2\"", 6.5),
    ("6 1/2", 6.5),
    ("1/2\"", 0.5),
    ("66.25", 66.25),
    ("  42 \"  ", 42.0),
    ("5\u20326\u2033", 66.0),   # prime / double prime
    ("5\u20196\u201d", 66.0),   # smart quotes
    ("5'6''", 66.0),            # two single quotes as inch mark
    ("0'6\"", 6.0),
]


@pytest.mark.parametrize("text,inches", CASES)
def test_parse_length(text, inches):
    assert parse_length(text) == pytest.approx(inches)


@pytest.mark.parametrize("text", [
    "", "   ", "abc", "5'6'", "5 6", "1/0", "-5'", "0", "0'", "5'6\"7", "''", "5.5.5", "1/2/3",
])
def test_parse_length_rejects(text):
    with pytest.raises(ValueError):
        parse_length(text)
