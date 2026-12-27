"""Tests for numeric package version comparisons."""

import pytest

from lightly.utils import version_compare


@pytest.mark.parametrize(
    ("v0", "v1", "expected"),
    [
        ("0.1.4", "1.2.0", -1),
        ("1.1.0", "1.2.0", -1),
        ("1.2.0", "1.1.0", 1),
        ("1.2.0", "0.1.4", 1),
        ("1.2.0", "1.2.0", 0),
        ("1.1.3", "1.1.2", 1),
        ("1.1.9", "1.1.10", -1),
        ("1.10.0", "1.9.9", 1),
        ("1.9.9", "2.0.0", -1),
    ],
)
def test_version_compare(v0: str, v1: str, expected: int) -> None:
    assert version_compare.version_compare(v0=v0, v1=v1) == expected


@pytest.mark.parametrize(
    ("v0", "v1"),
    [
        ("1.2", "1.1.0"),
        ("1.2.0.1", "1.1.0"),
        ("1.0.7", "1.1.0.dev1"),
        ("1.1.0.dev1", "1.1.0rc1"),
        ("1.1.0", "1.2"),
        ("1.1.0", "1.2.0.1"),
        ("1.1.0", "1.1.0rc1"),
    ],
)
def test_version_compare_invalid_version(v0: str, v1: str) -> None:
    with pytest.raises(ValueError):
        version_compare.version_compare(v0=v0, v1=v1)
