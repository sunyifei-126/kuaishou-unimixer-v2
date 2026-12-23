"""Chronological request data and packing without candidate padding."""

import json
import random
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch

Vocab = dict[str, dict[str, int]]
TASKS = ("click", "follow", "like", "comment", "forward", "long_view")


def check_id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("IDs must be nonempty strings")


def check_events(events, now):
    if not isinstance(events, list):
        raise ValueError("expected a list of [timestamp, ID] pairs")
    last = None
    for time, key in events:
        if type(time) is not int or time >= now or (last is not None and time < last):
            raise ValueError("history must be ordered and strictly earlier than the request")
        check_id(key)
        last = time


def validate(row: dict, tasks: tuple[str, ...] = ()):
    for field in ("request", "user", "tab"):
        check_id(row[field])
    if type(row["time"]) is not int:
        raise ValueError("time must be an integer")
    check_events(row["history"], row["time"])
    if not isinstance(row["candidates"], list) or not row["candidates"]:
        raise ValueError("a request needs one or more candidates")
    seen = set()
    for item in row["candidates"]:
        check_id(item["video"])
        if item["video"] in seen:
            raise ValueError("duplicate candidate within request")
        seen.add(item["video"])
        check_events(item["audience"], row["time"])
        for task in tasks:
            value = item["labels"][task]
            if type(value) is not int or value not in (0, 1):
                raise ValueError(f"{task} must be 0 or 1")


def read(path: Path, tasks: tuple[str, ...] = ()) -> list[dict]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                validate(row, tasks)
                if row["request"] in seen:
                    raise ValueError("duplicate request ID")
                seen.add(row["request"])
                rows.append(row)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path} line {line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path} contains no requests")
    return rows


def write(path: Path, rows: Iterable[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")


def fit_vocab(rows: list[dict]) -> Vocab:
    vocab: Vocab = {"user": {}, "video": {}, "tab": {}}

    def add(field, key):
        table = vocab[field]
        table.setdefault(key, len(table) + 2)  # 0 padding, 1 unknown

    for row in rows:
        add("user", row["user"])
        add("tab", row["tab"])
        for _, video in row["history"]:
            add("video", video)
        for item in row["candidates"]:
            add("video", item["video"])
            for _, user in item["audience"]:
                add("user", user)
    return vocab


def sizes(vocab: Vocab) -> dict[str, int]:
    return {name: len(table) + 2 for name, table in vocab.items()}


def pack(rows: list[dict], vocab: Vocab, length: int, tasks: tuple[str, ...] = ()):
    """Pack B requests and N real candidates. Position 0 is the most recent event."""
    if not rows or length < 1:
        raise ValueError("need rows and positive history length")

    def ids(field, events):
        recent = [vocab[field].get(key, 1) for _, key in reversed(events[-length:])]
        return recent + [0] * (length - len(recent))

    fields = defaultdict(list)
    for i, row in enumerate(rows):
        for key in ("user", "tab"):
            fields[key].append(vocab[key].get(row[key], 1))
        fields["history"].append(ids("video", row["history"]))
        for item in row["candidates"]:
            fields["owner"].append(i)
            fields["video"].append(vocab["video"].get(item["video"], 1))
            fields["audience"].append(ids("user", item["audience"]))
            if tasks:
                fields["labels"].append([item["labels"][t] for t in tasks])
    return {
        k: torch.tensor(v, dtype=torch.float32 if k == "labels" else torch.long)
        for k, v in fields.items()
    }


def batches(rows, batch_size: int, rng: random.Random | None = None) -> Iterator[list[dict]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if rng is not None:
        rows = rows.copy()
        rng.shuffle(rows)
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def generate(out: Path, count: int, seed: int):
    """Simulate exposures, then append observed clicks to both histories."""
    if count < 10:
        raise ValueError("need at least 10 requests")
    rng = random.Random(seed)
    histories = defaultdict(lambda: deque(maxlen=100))
    audiences = defaultdict(lambda: deque(maxlen=100))
    rows = []
    for now in range(count):
        user = rng.randrange(32)
        uid = f"u{user}"
        candidates = []
        for video in rng.sample(range(48), rng.randint(2, 5)):
            vid = f"v{video}"
            affinity = user % 4 == video % 4
            click = rng.random() < (0.87 if affinity else 0.48 if video < 12 else 0.09)
            labels = {"click": int(click)}
            for task, p in zip(TASKS[1:], (0.11, 0.55, 0.15, 0.09, 0.75), strict=True):
                labels[task] = int(click and rng.random() < (p if affinity else p * 0.6))
            candidates.append(
                {"video": vid, "audience": list(audiences[vid]), "labels": labels}
            )
        rows.append(
            {
                "request": f"r{now}",
                "time": now,
                "user": uid,
                "tab": str(now % 3),
                "history": list(histories[uid]),
                "candidates": candidates,
            }
        )
        for item in candidates:
            if item["labels"]["click"]:
                histories[uid].append([now, item["video"]])
                audiences[item["video"]].append([now, uid])
    a, b = count * 7 // 10, count * 85 // 100
    for name, split in (("train", rows[:a]), ("valid", rows[a:b]), ("test", rows[b:])):
        write(out / f"{name}.jsonl", split)
