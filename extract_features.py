"""Build the four-view CLIP cache in manifest order from original images."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from nesy_zsdg.encoder import encode_views, encoder
from nesy_zsdg.model import PROFILES
from prepare_ontology import ROOT, digest, verify, verify_bank

SIZES = {"PACS": 9991, "VLCS": 10729, "OfficeHome": 15588, "DomainNet": 596006}
DIM = {"RN50": 1024, "ViT-B-16": 512, "ViT-L-14": 768}
LAYOUT = {
    "PACS": "pacs/images",
    "VLCS": "VLCS",
    "OfficeHome": "office_home_dg",
    "DomainNet": "domainnet/images",
}


class Images(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                return self.transform(image.convert("RGB"))
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot read {path}") from error


def paths_for(args, ds, *, check=True):
    manifest = verify(ROOT / "resources", Path(ds + ".tsv"))
    root = args.data_root / ds
    if not root.is_dir():
        root = args.data_root / LAYOUT[ds]
    paths = [
        root / line.split("\t", 1)[0] for line in manifest.read_text().splitlines()
    ]
    if len(paths) != SIZES[ds]:
        raise ValueError(f"Unexpected manifest length for {ds}")
    if not check:
        return paths
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Check --data-root and {manifest}."
            )
    print(ds, len(paths), "paths found", flush=True)
    return paths


def ranges(name, ds, n):
    ends = [416401, n] if ds == "DomainNet" and name != "ViT-B-16" else [n]
    start = 0
    for end in ends:
        while start < end:
            stop = min(start + 8192, end)
            yield start, stop
            start = stop


@torch.inference_mode()
def extract(args, name, ds, paths, net, transform):
    dest = args.assets / name / ds
    if (dest / "views.npz").exists():
        raise FileExistsError(
            f"Legacy cache in {dest}. Use a fresh --assets directory."
        )
    info = dest / "extraction.json"
    settings = {
        "model": name,
        "dataset": ds,
        "batch_size": args.batch_size,
        "device": args.device,
        "torch": str(torch.__version__),
        "transform": re.sub(r" at 0x[0-9a-fA-F]+>", ">", str(transform)),
        "root": str(paths[0].resolve()),
        "version": 1,
    }
    if info.exists():
        if not args.resume or json.loads(info.read_text()) != settings:
            raise ValueError(
                f"Existing extraction in {dest}. Use --resume with identical settings or a fresh --assets."
            )
    else:
        if any(dest.glob("*.npy")):
            raise FileExistsError(f"Untracked cache in {dest}")
        info.write_text(json.dumps(settings, indent=2))
    for start, stop in ranges(name, ds, len(paths)):
        file = dest / f"{start:06d}.npy"
        checksum = file.with_suffix(".sha256")
        if file.exists() and checksum.exists():
            if digest(file) != checksum.read_text():
                raise ValueError(f"Damaged block: {file}")
            continue
        loader = DataLoader(
            Images(paths[start:stop], transform),
            batch_size=args.batch_size,
            num_workers=args.workers,
            pin_memory=args.device.startswith("cuda"),
        )
        rows = [encode_views(net, x.to(args.device), name, ds).cpu() for x in loader]
        arr = torch.cat(rows).numpy()
        if arr.shape != (stop - start, 4, DIM[name]) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid features for {file}")
        tmp = file.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.save(stream, arr)
        tmp.replace(file)
        checksum.write_text(digest(file))
        print(name, ds, stop, "/", len(paths), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--model", choices=list(PROFILES))
    p.add_argument("--dataset", choices=list(SIZES))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Check file paths and resource hashes without encoding",
    )
    args = p.parse_args()
    torch.set_num_threads(3)
    models = [args.model] if args.model else list(PROFILES)
    datasets = [args.dataset] if args.dataset else list(SIZES)
    weights = {}
    for name in models:
        weights[name] = verify(args.assets, Path("weights") / (name + ".pt"))
        for ds in datasets:
            verify_bank(args.assets, name, ds)
    paths = {ds: paths_for(args, ds) for ds in datasets}
    if args.check_only:
        return
    for name in models:
        net, transform = encoder(weights[name], name, args.device)
        for ds in datasets:
            extract(args, name, ds, paths[ds], net, transform)
        del net


if __name__ == "__main__":
    main()
