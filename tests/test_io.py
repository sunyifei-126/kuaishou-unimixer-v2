import json

import pytest
import torch

from unimixer import Config
from unimixer.cli import main
from unimixer.data import TASKS, fit_vocab, pack, read, validate, write
from unimixer.engine import load_checkpoint, predict, train
from unimixer.metrics import auc


def test_recency_vocab_and_masks(rows):
    vocab = fit_vocab(rows[:1])
    batch = pack(rows, vocab, 2)
    assert batch["owner"].tolist() == [0, 0, 1]
    assert batch["user"][1] == 1
    assert batch["history"].tolist() == [[vocab["video"]["a"], vocab["video"]["c"]], [0, 0]]
    assert batch["audience"][1].eq(0).all()
    assert "labels" not in batch


@pytest.mark.parametrize("events", [[[8, "x"]], [[9, "x"]], [[4, "x"], [3, "y"]]])
@pytest.mark.parametrize("domain", ["history", "audience"])
def test_reject_temporal_leakage(rows, events, domain):
    row = rows[0]
    target = row if domain == "history" else row["candidates"][0]
    target[domain] = events
    with pytest.raises(ValueError, match="strictly earlier"):
        validate(row)


def test_duplicate_and_missing_labels(tmp_path, rows):
    file = tmp_path / "samples.jsonl"
    write(file, rows * 2)
    with pytest.raises(ValueError, match="duplicate request"):
        read(file)
    del rows[0]["candidates"][0]["labels"]["click"]
    write(file, rows)
    assert read(file) == rows
    with pytest.raises(ValueError, match="click"):
        read(file, ("click",))


def test_split_order(tmp_path, rows):
    write(tmp_path / "train.jsonl", rows[1:])
    write(tmp_path / "valid.jsonl", rows[:1])
    with pytest.raises(ValueError, match="precede"):
        train(Config(), tmp_path, tmp_path / "x.pt")


def test_auc_handles_ties_and_single_class():
    y = torch.tensor([0, 1, 1, 0])
    assert auc(torch.tensor([0.0, 0.0, 1.0, -1.0]), y) == 0.875
    assert auc(y, y) == 1
    assert auc(y, torch.zeros_like(y)) is None


def test_end_to_end_cli(tmp_path, capsys):
    data, save = str(tmp_path), str(tmp_path / "best.pt")
    main(["generate", "--count", "36", "--out", data])
    main(["train", "--epochs", "2", "--data", data, "--checkpoint", save])
    history = [json.loads(line) for line in capsys.readouterr().out.splitlines()][1:]
    state = torch.load(save, weights_only=True)
    assert state["valid"]["log_loss"] == min(r["valid"]["log_loss"] for r in history)
    test = tmp_path / "test.jsonl"
    main(["evaluate", "--input", str(test), "--checkpoint", save])
    metrics = json.loads(capsys.readouterr().out)
    out = tmp_path / "scores.jsonl"
    main(["predict", "--input", str(test), "--checkpoint", save, "--out", str(out)])
    outputs = [json.loads(row) for row in out.read_text().splitlines()]
    assert metrics["candidates"] == sum(len(r["candidates"]) for r in outputs)
    model, vocab = load_checkpoint(save)
    rows = read(test)
    assert predict(model, vocab, rows) == outputs
    assert all(
        0 < score < 1
        for item in outputs[0]["candidates"]
        for score in item["probabilities"].values()
    )


def test_kuairand_simultaneous_events_and_six_heads(tmp_path):
    source = tmp_path / "fixture.csv"
    source.write_text(
        "time_ms,user_id,video_id,tab,is_click,is_like,is_follow,is_forward,is_comment,long_view\n"
        "30,u,v,1,0,0,0,0,0,0\n"
        "10,u,v,1,1,1,0,0,0,1\n"
        "10,u,w,1,0,0,0,0,0,0\n"
        "20,u,v,1,0,0,0,0,0,0\n"
    )
    main(["kuairand", "--csv", str(source), "--out", str(tmp_path)])
    train_rows = read(tmp_path / "train.jsonl", TASKS)
    assert len(train_rows) == 2 and not any(r["history"] for r in train_rows)
    for name in ["valid", "test"]:
        row = read(tmp_path / f"{name}.jsonl", TASKS)[0]
        assert row["history"] == [[10, "v"]]
        assert row["candidates"][0]["audience"] == [[10, "u"]]
    cfg = Config(variant="seq", tasks=TASKS, history=100)
    path = tmp_path / "six.pt"
    train(cfg, tmp_path, path, epochs=1)
    model, vocab = load_checkpoint(path)
    result = predict(model, vocab, train_rows)
    assert tuple(result[0]["candidates"][0]["probabilities"]) == TASKS
