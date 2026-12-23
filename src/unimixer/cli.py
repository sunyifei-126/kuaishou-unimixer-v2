"""Command line for synthetic and KuaiRand experiments."""

import argparse
import json
from pathlib import Path

import torch

from .data import generate, read, write
from .engine import evaluate, load_checkpoint, predict, train
from .kuairand import convert
from .model import Config
from .report import render


def main(argv=None):
    parser = argparse.ArgumentParser(description="UniMixer-V2 request ranking")
    commands = parser.add_subparsers(dest="command", required=True)

    synth = commands.add_parser("generate", help="Create chronological artificial requests")
    synth.add_argument("--out", type=Path, required=True)
    synth.add_argument("--count", type=int, default=512)
    synth.add_argument("--seed", type=int, default=17)

    kuai = commands.add_parser("kuairand", help="Convert a prefix of a local interaction CSV")
    kuai.add_argument("--csv", type=Path, required=True)
    kuai.add_argument("--out", type=Path, required=True)
    kuai.add_argument("--limit", type=int, default=10000)
    kuai.add_argument("--history", type=int, default=100)

    fit = commands.add_parser("train", help="Save the lowest validation log-loss checkpoint")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--config", type=Path)
    fit.add_argument("--variant", choices=("base", "seq", "ui"))
    fit.add_argument("--experts", type=int)
    fit.add_argument("--epochs", type=int, default=4)
    fit.add_argument("--lr", type=float, default=0.003)
    fit.add_argument("--seed", type=int, default=17)

    test = commands.add_parser("evaluate", help="Compute per-task AUC and log loss")
    score = commands.add_parser("predict", help="Score candidates in input order")
    inspect = commands.add_parser(
        "inspect", help="Render one request as a local attention report"
    )
    inspect.add_argument("--checkpoint", type=Path, required=True)
    inspect.add_argument("--input", type=Path, required=True)
    inspect.add_argument("--out", type=Path, required=True)
    for sub in (test, score):
        sub.add_argument("--input", type=Path, required=True)
    score.add_argument("--out", type=Path)
    for sub in (fit, test, score):
        sub.add_argument("--checkpoint", type=Path, required=True)
        sub.add_argument("--batch-size", type=int, default=32, help="Number of requests")

    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == "generate":
        generate(args.out, args.count, args.seed)
        print(json.dumps({"requests": args.count, "seed": args.seed}))
    elif args.command == "kuairand":
        print(json.dumps(convert(args.csv, args.out, args.limit, args.history)))
    elif args.command == "train":
        kwargs = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
        for field in ("variant", "experts"):
            if getattr(args, field) is not None:
                kwargs[field] = getattr(args, field)
        history = train(
            Config(**kwargs),
            args.data,
            args.checkpoint,
            args.epochs,
            args.batch_size,
            args.lr,
            args.seed,
        )
        for record in history:
            print(json.dumps(record))
    else:
        model, vocab = load_checkpoint(args.checkpoint)
        if args.command == "inspect":
            rows = read(args.input)
            if len(rows) != 1:
                parser.error("inspect requires exactly one request")
            page = render(model, vocab, rows[0])
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(page, encoding="utf-8")
        elif args.command == "evaluate":
            rows = read(args.input, model.cfg.tasks)
            print(json.dumps(evaluate(model, vocab, rows, args.batch_size)))
        else:
            results = predict(model, vocab, read(args.input), args.batch_size)
            if args.out is not None:
                write(args.out, results)
            else:
                for row in results:
                    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
