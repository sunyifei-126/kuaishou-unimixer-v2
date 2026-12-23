"""Score the bundled request with a saved checkpoint."""

import sys
from pathlib import Path

import torch

from unimixer.data import read
from unimixer.engine import load_checkpoint, predict

if __name__ == "__main__":
    torch.set_num_threads(1)
    model, vocab = load_checkpoint(Path(sys.argv[1]))
    rows = read(Path(__file__).with_name("request.jsonl"))
    for result in predict(model, vocab, rows):
        for candidate in result["candidates"]:
            print(candidate["video"], candidate["probabilities"])
