"""Venue matching (engine/venues.py): the strict rules on real CORE rows that once went wrong."""

import pandas as pd
import pytest

from engine.venues import TIER, acronym_key, match_conference, name_key, rank_label

CORE_ROWS = [
    ("International Conference on Human Factors in Computing Systems", "CHI", "A*"),
    ("International Joint Conference on Artificial Intelligence", "IJCAI", "A*"),
    ("International Conference on Artificial Intelligence", "IC-AI", "National: USA"),
    ("ACM Special Interest Group on Management of Data Conference", "SIGMOD", "A*"),
    ("International Conference on Management of Data", "COMAD", "National: India"),
    ("ACM Conference on Applications, Technologies, Architectures, and Protocols for Computer Communication", "SIGCOMM", "A*"),
    ("ACM Symposium on Applied Computing", "SAC", "Multiconference"),
    ("Applied Computing Conference", "ACC", "C"),
    ("International Conference on Information and Communications Security", "ICICS", "C"),
    ("Advances in Neural Information Processing Systems (was NIPS)", "NEURIPS", "A*"),
    ("ACM Multimedia", "ACMMM", "A*"),
    ("IEEE International Conference on Pervasive Computing and Communications", "PERCOM", "A*"),
]


@pytest.fixture(scope="module")
def core():
    table = pd.DataFrame(CORE_ROWS, columns=["title", "acronym", "rank"])
    table["key"] = table["title"].map(name_key)
    return table


@pytest.mark.parametrize("openalex_name, expected", [
    ("CHI Conference on Human Factors in Computing Systems", "A*"),
    ("International Joint Conference on Artificial Intelligence", "A*"),             # not the national IC-AI
    ("ACM SIGMOD International Conference on Management of Data (SIGMOD)", "A*"),     # not COMAD
    ("ACM SIGCOMM Conference (SIGCOMM)", "A*"),                                      # the name is only the acronym
    ("neural information processing systems", "A*"),                                 # contained in the CORE name
    ("ACM International Conference on Multimedia (ACM MM)", "A*"),                   # "ACM MM" = ACMMM
    ("ACM Symposium on Applied Computing", "Multiconference"),                      # CORE says unranked: no C from ACC
])
def test_conference_matches(core, openalex_name, expected):
    match = match_conference(openalex_name, core)
    assert match is not None and match["rank"] == expected


@pytest.mark.parametrize("openalex_name", [
    "International Conference on Information, Communications & Signal Processing (ICICS)",  # same acronym, other venue
    "CHI Conference Extended Abstracts on Human Factors in Computing Systems (CHI EA)",       # satellite event
    "IEEE International Conference on Pervasive Computing and Communications Workshops (PerCom Workshops)",
    "Computing Conference",                                                                   # too vague
])
def test_strict_rejections(core, openalex_name):
    assert match_conference(openalex_name, core) is None


def test_tiers_and_labels():
    assert TIER["A*"] == TIER["Q1"] < TIER["A"] == TIER["Q2"] < TIER["B"] < TIER["C"] == TIER["Q4"]
    assert rank_label("A*") == "an A* conference" and rank_label("B") == "a B conference" and rank_label("Q1") == "a Q1 journal"
    assert acronym_key("K-CAP") == "KCAP" and acronym_key("ACM MM") == "ACMMM"
