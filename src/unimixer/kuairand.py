"""Convert a bounded sample from one local KuaiRand interaction log."""

import csv
from collections import defaultdict, deque
from itertools import groupby, islice
from pathlib import Path

from .data import TASKS, check_id, write


def convert(source: Path, out: Path, limit: int, history: int) -> dict[str, int]:
    """Keep one example per exposure. Only earlier clicks enter a history."""
    if limit < 3 or history < 1:
        raise ValueError("need limit >= 3 and a positive history")
    fields = {name: f"is_{name}" if name != "long_view" else name for name in TASKS}
    logs = []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"user_id", "video_id", "tab", "time_ms", *fields.values()}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {sorted(missing)}")
        for idx, event in enumerate(islice(reader, limit)):
            uid, vid, tab = event["user_id"], event["video_id"], event["tab"]
            for value in (uid, vid, tab):
                check_id(value)
            labels = {t: int(event[key]) for t, key in fields.items()}
            if not set(labels.values()) <= {0, 1}:
                raise ValueError(f"invalid binary feedback at row {idx + 2}")
            logs.append((int(event["time_ms"]), idx, uid, vid, tab, labels))
    logs.sort(key=lambda row: row[0])
    times = sorted({row[0] for row in logs})
    if len(times) < 3:
        raise ValueError("need at least three distinct timestamps")
    a = min(len(times) - 2, len(times) * 7 // 10)
    b = min(len(times) - 1, max(a + 1, len(times) * 85 // 100))
    videos = defaultdict(lambda: deque(maxlen=history))
    users = defaultdict(lambda: deque(maxlen=history))
    counts = {}
    bounds = [0, a, b, len(times)]
    groups = groupby(logs, key=lambda row: row[0])

    def samples(n_times):
        for now, group in islice(groups, n_times):
            batch = list(group)
            for _, idx, uid, vid, tab, labels in batch:
                item = {"video": vid, "audience": list(users[vid]), "labels": labels}
                yield {
                    "request": f"exposure-{idx}",
                    "time": now,
                    "tab": tab,
                    "user": uid,
                    "history": list(videos[uid]),
                    "candidates": [item],
                }
            # Delay every update in this group until all simultaneous impressions are emitted.
            for _, _, uid, vid, _, labels in batch:
                if labels["click"]:
                    users[vid].append([now, uid])
                    videos[uid].append([now, vid])

    for i, name in enumerate(("train", "valid", "test")):
        n = bounds[i + 1] - bounds[i]
        start, end = times[bounds[i]], times[bounds[i + 1] - 1]
        counts[name] = sum(start <= row[0] <= end for row in logs)
        write(out / f"{name}.jsonl", samples(n))
    return counts
