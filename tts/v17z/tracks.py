"""Cache fixed CREPE tracks on exactly the training utterance time grid."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from voca.crepe_pitch import track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    rows = list(map(json.loads, args.manifest.read_text().splitlines()))

    def read(row):
        dst = args.output / Path(row["path"]).with_suffix(".npz")
        wave = (
            None
            if dst.exists()
            else torch.load(args.features / row["path"], weights_only=True)[
                "wave"
            ].float()
        )
        return dst, wave

    with ThreadPoolExecutor(4) as pool:
        for i, (dst, w) in enumerate(pool.map(read, rows, buffersize=12)):
            if w is not None:
                hz, p = track(w.cuda())
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp, fix50=hz.cpu().numpy(), fix50_p=p.cpu().numpy()
                )
                tmp.replace(dst)
            if i % 250 == 0:
                print(i, len(rows), flush=True)


if __name__ == "__main__":
    main()
