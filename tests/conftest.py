import pytest
import torch

from unimixer.data import fit_vocab, pack, sizes


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(29)
    torch.set_num_threads(1)


@pytest.fixture
def rows():
    return [
        {
            "time": 8,
            "request": "a",
            "tab": "1",
            "user": "x",
            "history": [[1, "b"], [2, "c"], [4, "a"]],
            "candidates": [
                {"video": "a", "audience": [[4, "y"]], "labels": {"click": 1, "like": 0}},
                {"video": "b", "audience": [], "labels": {"click": 0, "like": 0}},
            ],
        },
        {
            "time": 9,
            "request": "b",
            "tab": "1",
            "user": "z",
            "history": [],
            "candidates": [
                {"video": "c", "audience": [], "labels": {"click": 1, "like": 1}},
            ],
        },
    ]


@pytest.fixture
def packed(rows):
    vocab = fit_vocab(rows)
    return pack(rows, vocab, 2, ("click", "like")), sizes(vocab)
