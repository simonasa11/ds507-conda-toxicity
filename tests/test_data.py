import pandas as pd
import pytest

from ds507.common import INTENTS
from ds507.data import clean, group_split, normalize, verify_split


def test_case_whitespace_and_compatibility_normalization():
    assert normalize(" ＧＧ\tteam\n") == "gg team"
    assert normalize("ＧＧ!") == "gg!"


def test_blank_and_conflicting_text_removed_before_deduplication():
    sample = pd.DataFrame(
        [
            (6, 5, 5, "save", "A"),
            (1, 1, 1, "  ", "O"),
            (2, 2, 2, "ＧＧ", "O"),
            (3, 3, 3, "gG", "I"),
            (8, 6, 6, "save", "A"),
            (5, 4, 4, "scum", "E"),
        ],
        columns=["row_id", "match_id", "conversation_id", "text", "intent"],
    )
    result, stats = clean(sample)
    assert result.row_id.tolist() == [5, 6]
    assert result.label.tolist() == [1, 0]
    assert stats == {
        "blank": 1,
        "conflicting_duplicate_rows": 2,
        "conflicting_duplicate_groups": 1,
        "consistent_duplicate_rows_removed": 1,
    }


def test_grouped_split_is_reproducible_and_exhaustive():
    rows = [
        (4 * match + j, match, match, f"unique {match} {j}", intent)
        for match in range(35)
        for j, intent in enumerate(INTENTS)
    ]
    frame = pd.DataFrame(
        rows, columns=["row_id", "match_id", "conversation_id", "normalized", "intent"]
    )
    first, second = group_split(frame), group_split(frame)
    assert sum(len(part) for part in first.values()) == len(frame)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
    corrupted = dict(first)
    corrupted["test"] = pd.concat([first["test"], first["train"].iloc[:1]])
    with pytest.raises(ValueError, match="overlaps"):
        verify_split(corrupted)
