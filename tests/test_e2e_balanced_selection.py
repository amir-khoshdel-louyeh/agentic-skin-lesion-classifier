"""Balanced exact selection: TOTAL cases split across the eight classes."""

import sys
from collections import Counter

import pytest

from control.eval import DX_TO_CLASS
from tools.run_isic2019_e2e import (balanced_quotas, choose_cases, parse_args)


def _cases(per_class: int = 5, unk: int = 3) -> list[dict[str, str]]:
    cases = []
    for code, name in DX_TO_CLASS.items():
        for index in range(per_class):
            cases.append({"stem": f"{code}_{index}", "truth": name})
    for index in range(unk):
        cases.append({"stem": f"UNK_{index}", "truth": "UNK"})
    return cases


def test_sixteen_cases_split_two_per_class():
    selected, selection = choose_cases(
        _cases(), requested_mode="exact", requested_seed=7,
        requested_total=16)

    assert len(selected) == 16
    assert Counter(case["truth"] for case in selected) == {
        name: 2 for name in DX_TO_CLASS.values()}
    assert all(case["truth"] != "UNK" for case in selected)
    assert selection["selection_mode"] == "exact"
    assert sorted(selection["quotas"].values()) == [2] * 8
    assert sum(selection["quotas"].values()) == 16


def test_selection_is_reproducible_from_the_seed():
    first, _ = choose_cases(_cases(), "exact", None, 11, 16)
    second, _ = choose_cases(_cases(), "exact", None, 11, 16)
    other, _ = choose_cases(_cases(), "exact", None, 12, 16)

    assert [c["stem"] for c in first] == [c["stem"] for c in second]
    assert [c["stem"] for c in first] != [c["stem"] for c in other]


def test_remainder_is_spread_across_classes():
    selected, selection = choose_cases(_cases(), "exact", None, 3, 20)

    assert len(selected) == 20
    assert sorted(selection["quotas"].values()) == [2] * 4 + [3] * 4


def test_balanced_never_selects_unk():
    _, selection = choose_cases(_cases(), "exact", None, 5, 8)

    assert set(selection["quotas"]) == set(DX_TO_CLASS)


def test_balanced_quotas_are_seeded_and_even():
    first = balanced_quotas(20, __import__("random").Random(3))
    second = balanced_quotas(20, __import__("random").Random(3))

    assert first == second
    assert sum(first.values()) == 20


def test_balanced_conflicts_with_explicit_quotas():
    with pytest.raises(ValueError, match="mutually exclusive"):
        choose_cases(_cases(), "exact", {"MEL": 2}, 1, 16)


def test_balanced_requires_exact_mode():
    with pytest.raises(ValueError, match="requires --selection exact"):
        choose_cases(_cases(), "random", None, 1, 16)


def test_balanced_cannot_exceed_available_images():
    with pytest.raises(ValueError, match="only 1 are available"):
        choose_cases(_cases(per_class=1), "exact", None, 1, 16)


def test_cli_accepts_balanced(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run", "--balanced", "16", "--seed", "5"])

    args = parse_args()

    assert args.balanced == 16
    assert args.quotas is None
    assert args.selection is None


def test_cli_rejects_balanced_with_random_selection(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["run", "--balanced", "16", "--selection", "random"])

    with pytest.raises(SystemExit):
        parse_args()


def test_cli_rejects_balanced_with_quotas(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["run", "--balanced", "16", "--selection", "exact",
         "--quota", "MEL=2"])

    with pytest.raises(SystemExit):
        parse_args()
