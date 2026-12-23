"""Self-contained HTML report for one request, with live attention weights."""

from html import escape

import torch

from .data import Vocab
from .engine import predict
from .model import UniMixer

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>UniMixer-V2 | Request explorer</title>
<style>
*{box-sizing:border-box} body{font:16px/1.5 system-ui,sans-serif;color:#162d38;
max-width:960px;margin:3rem auto;padding:0 1rem;background:#f6f8f8}
small{color:#006859;letter-spacing:.12em;font-weight:bold} h1{line-height:1.15;margin:.5em 0}
p{color:#46616d} details{border:1px solid #ccd9de;border-radius:12px;margin:1rem 0;
background:white;overflow:hidden} summary{cursor:pointer;padding:1rem}
summary:hover,summary:focus{background:#edf9f6} b{display:inline-block;min-width:6rem}
span{display:inline-block;margin-right:1.2rem;font-variant-numeric:tabular-nums}
section{padding:0 1rem 1rem;overflow:auto} table{width:100%;min-width:460px;border-collapse:collapse}
th,td{text-align:left;padding:.5rem;border-bottom:1px solid #e4ebee}
td{width:30%;font-variant-numeric:tabular-nums;background-clip:content-box}
td div{padding:.35rem;background:linear-gradient(90deg,var(--tint) var(--share),#f5f7f8 0)}
caption{text-align:left;padding-top:1rem;font-weight:650;color:#436076}
</style>
<body><small>UNIMIXER-V2 &nbsp; / &nbsp; REQUEST EXPLORER</small>
"""


def cell(value: float, tint: str) -> str:
    return f'<td><div style="--tint:{tint};--share:{value:.4%}">{value:.2%}</div></td>'


def table(layer: int, weights: torch.Tensor, events: list) -> str:
    rows = []
    for pos, label in events:
        video, audience = weights[:, pos].tolist()
        rows.append(
            f"<tr><th>{escape(label)}</th>{cell(video, '#acebdc')}"
            f"{cell(audience, '#c6dcff')}</tr>"
        )
    return (
        f"<table><caption>Layer {layer}</caption>"
        "<thead><tr><th>Event · time</th><th>Video query</th><th>Audience query</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def render(model: UniMixer, vocab: Vocab, row: dict) -> str:
    if model.cfg.variant == "base":
        raise ValueError("inspect requires the seq or ui variant")
    length = model.cfg.history
    traces = []

    def capture(module, args, weights):
        # The UI user call has only L keys. Joint and UI item calls have 2L.
        if weights.size(-1) == 2 * length:
            traces.append(weights[:, -2:].detach().cpu())

    hooks = [block.attention.register_forward_hook(capture) for block in model.blocks]
    try:
        result = predict(model, vocab, [row])[0]
    finally:
        for hook in hooks:
            hook.remove()
    parts = [
        PAGE,
        f"<h1>Request {escape(row['request'])}</h1>",
        f"<p>{len(row['candidates'])} candidates · {model.cfg.depth} layers · "
        f"{model.cfg.variant.upper()} backbone</p>",
        "<p>Expand a candidate to inspect both item queries. Each column distributes attention "
        "over all available events in that layer. The bars describe retrieval weights. "
        "They do not measure causal effects on a score.</p>",
    ]
    for i, (item, scored) in enumerate(
        zip(row["candidates"], result["candidates"], strict=True)
    ):
        scores = "".join(
            f"<span>{escape(task)} {value:.2%}</span>"
            for task, value in scored["probabilities"].items()
        )
        parts.append(
            f"<details{' open' if i == 0 else ''}><summary>"
            f"<b>{escape(item['video'])}</b>{scores}</summary><section>"
        )
        events = []
        for start, name, history in [
            (0, "Video", row["history"]),
            (length, "Viewer", item["audience"]),
        ]:
            for j, (time, key) in enumerate(reversed(history[-length:])):
                events.append((start + j, f"{name} {key} · {time}"))
        if events:
            parts.extend(
                table(layer, weights[i], events) for layer, weights in enumerate(traces, 1)
            )
        else:
            parts.append("<p>No earlier events. Both retrieval outputs are zero.</p>")
        parts.append("</section></details>")
    return "".join(parts) + "</body></html>"
