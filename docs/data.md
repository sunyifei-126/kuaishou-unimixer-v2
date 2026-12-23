# Data and evaluation

[English README](../README.md) · [中文说明](../README.zh-CN.md)

## Request contract

The JSONL reader expects one object per line. For clarity this example wraps a labeled record across lines.

```json
{
  "request": "r1",
  "time": 18,
  "user": "u2",
  "tab": "0",
  "history": [[9, "v8"], [12, "v4"]],
  "candidates": [
    {"video": "v1", "audience": [[11, "u1"]], "labels": {"click": 1, "like": 0}},
    {"video": "v5", "audience": [], "labels": {"click": 0, "like": 0}}
  ]
}
```

- Use non-empty string identifiers. Keep request IDs unique across splits and candidate IDs unique within each request.
- Use integers in the same time unit everywhere. List histories in ascending time order. Every event must predate its request. Only include feedback that would have been observable then.
- Keep at least one candidate. Each configured task needs a binary integer label for training and evaluation. Omit the labels for prediction. No implicit negatives are sampled.
- The loader validates each record. Training also checks chronological separation and distinct request IDs between train and validation. When supplying an external test file, keep it strictly later than validation and disjoint from both earlier splits.
- `fit_vocab` learns user, video and tab IDs from the training split, including the histories. Unknown IDs map to 1 with a zero embedding. Padding maps to 0 and is masked out. An unknown event remains a valid event.
- `pack` keeps the most recent L events in each domain and reverses them so the newest event always gets position 0. It pads on the right. The `owner` vector identifies which of B requests each of N candidates belongs to.

## Generated data

`unimixer generate` draws 2–5 distinct candidates per request, from 48 videos and 32 users. A click depends on group match and popularity. Five other actions are drawn conditionally on the click. Histories update after the entire request. The generator retains at most 100 prior clicks per side and uses request-index boundaries at 70% and 85%. Validation and test can use earlier observed clicks, including clicks earlier in the same split. This simulates rolling histories with frozen parameters at evaluation time.

## KuaiRand log adapter

The six tasks follow Appendix B.1 of [UniMixer-V2](https://arxiv.org/html/2612.34300v1). Obtain the files from the [KuaiRand project](https://kuairand.com/) or its [Zenodo deposit](https://zenodo.org/records/10439422) under the source terms. The dataset is distributed separately. Cite [Gao et al., CIKM 2022](https://doi.org/10.1145/3511808.3557624) when using it.

```bash
unimixer kuairand --csv KuaiRand-1K/data/log_standard_4_22_to_5_08_1k.csv \
  --limit 10000 --history 100 --out runs/kuai
unimixer train --config configs/kuairand.json --data runs/kuai --checkpoint runs/kuai.pt
unimixer evaluate --checkpoint runs/kuai.pt --input runs/kuai/test.jsonl
```

| Log column | Use |
| --- | --- |
| `user_id`, `video_id`, `tab` | String categorical features |
| `time_ms` | Chronology and split boundaries |
| `is_click` | Click target and later history updates |
| `is_follow`, `is_like`, `is_comment`, `is_forward`, `long_view` | Other binary targets |

The dataset's click label has interface-specific semantics and can represent valid play. The converter preserves the logged value. It assumes feedback becomes available after that timestamp. It never feeds a current impression's feedback into its features.

The converter reads a bounded prefix, then sorts by time. Prefix selection can bias coverage if the file was grouped by user. At least three distinct timestamps are required. Each observed exposure becomes one request with one candidate. All examples sharing a timestamp remain in one split, with histories updated only after the group. Splits follow approximately 70/15/15 by distinct timestamp. The configuration caps **each** domain at 100, allowing up to 200 keys for item queries. This differs from the paper's benchmark preprocessing with a fixed input length of 100. The adapter uses two ID histories and a surface, without the full set of log features or exposure-bias corrections.

Both the converter and trainer are designed for small in-memory experiments. Adjust `--limit` and the model's `history` together to suit available memory. Use separate output directories for different data sources.

## Metrics and checkpoint

`evaluate` computes log loss from logits and per-task ROC AUC using average ranks for ties. One-class splits return JSON `null` for AUC. Request size affects weighting because every real candidate counts once. Both the synthetic and CSV runs select the checkpoint using validation loss. Checkpoints contain the model weights, configuration, vocabulary, selected epoch and validation summary. Keep checkpoints local when training on your own IDs.
