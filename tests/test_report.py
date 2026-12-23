import pytest

from unimixer import Config, UniMixer
from unimixer.data import fit_vocab, sizes
from unimixer.report import render


@pytest.mark.parametrize("variant", ["seq", "ui"])
def test_per_candidate_trace_and_escaping(rows, variant):
    vocab = fit_vocab(rows)
    model = UniMixer(Config(variant=variant, history=2), sizes(vocab))
    rows[0]["request"] = "<x>"
    page = render(model, vocab, rows[0])
    assert "&lt;x&gt;" in page and "<x>" not in page
    assert page.count("<table>") == 4
    assert "Video a · 4" in page and "Video b · 1" not in page
    assert "Viewer y · 4" in page
    assert "No earlier events" in render(model, vocab, rows[1])
