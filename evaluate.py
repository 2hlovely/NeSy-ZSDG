"""Evaluate NeSy-ZSDG on one configuration or the full matrix. Labels enter only after prediction."""

import argparse
import json
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from extract_features import SIZES, Images, paths_for
from nesy_zsdg.core import interventions
from nesy_zsdg.encoder import encode_batch, encode_views, encoder
from nesy_zsdg.model import PROFILES, Predictor, load_bank
from prepare_ontology import digest, verify, verify_bank

ROOT = Path(__file__).resolve().parent


def blocks(path, device):
    def tensor(a):
        return torch.from_numpy(a).to(device)

    if (path / "views.npz").exists():
        with np.load(path / "views.npz") as f:
            yield tensor(f["x"]), tensor(f["v"]), tensor(f["ids"])
        return
    files = sorted(path.glob("[0-9]*[0-9].npy"))
    if not files:
        raise FileNotFoundError(f"No feature blocks in {path}")
    offset = 0
    for file in files:
        if int(file.stem) != offset:
            raise ValueError(f"Missing or overlapping block at {offset}")
        if (path / "extraction.json").exists():
            checksum = file.with_suffix(".sha256")
            if not checksum.exists() or digest(file) != checksum.read_text():
                raise ValueError(f"Incomplete or damaged block: {file}")
        arr = tensor(np.load(file))
        offset += len(arr)
        yield arr[:, 0].contiguous(), arr[:, 1:], None


def measure(pred, manifest, ds):
    lines = manifest.read_text().splitlines()
    if len(lines) != len(pred) or len(pred) != SIZES[ds]:
        raise ValueError("Sample count mismatch")
    y, d = zip(*(line.rsplit("\t", 2)[1:] for line in lines))
    correct = pred == np.array(y, int)
    dom = np.array(d)
    scores = {
        str(key): 100 * float(correct[dom == key].mean()) for key in np.unique(dom)
    }
    if len(scores) != (6 if ds == "DomainNet" else 4):
        raise ValueError("Domain count mismatch")
    return dict(n=len(pred), accuracy=mean(scores.values()), domains=scores)


@torch.inference_mode()
def online(args, model, ds, predictor, net, transform):
    paths = paths_for(args, ds, check=False)
    loader = DataLoader(
        Images(paths, transform),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    start = time.monotonic()
    seen = extra = 0
    parts = []
    for step, pixels in enumerate(loader, 1):
        pixels = pixels.to(args.device, non_blocking=True)
        if args.all_views:
            z = encode_views(net, pixels, model, ds)
            y = predictor.predict(z[:, 0].contiguous(), z[:, 1:])
            extra += len(y)
        else:
            x = encode_batch(net, [pixels], model, ds)[:, 0]

            def additional(ids):
                nonlocal extra
                extra += len(ids)
                views = interventions(pixels[ids])[1:]
                return encode_batch(net, views, model, ds)

            y = predictor.predict_online(x, additional)
        parts.append(y.cpu().numpy())
        seen += len(y)
        if step == 1 or step % 100 == 0 or seen == len(paths):
            rate = seen / (time.monotonic() - start)
            print(
                f"{model} {ds} {seen}/{len(paths)} | {rate:.1f} img/s | extra views for {extra / seen:.1%} | ETA {(len(paths) - seen) / rate / 60:.1f} min",
                flush=True,
            )
    return np.concatenate(parts)


@torch.inference_mode()
def evaluate(args, model, ds, net, transform):
    assets, device, output = args.assets, args.device, args.output
    verify_bank(assets, model, ds)
    predictor = Predictor(load_bank(assets, model, ds, device), model, ds)
    if args.cached:
        pred = np.concatenate(
            [
                predictor.predict(x, v, ids).cpu().numpy()
                for x, v, ids in blocks(assets / model / ds, device)
            ]
        )
    else:
        pred = online(args, model, ds, predictor, net, transform)
    report = measure(pred, verify(ROOT / "resources", Path(ds + ".tsv")), ds)
    dest = output / model
    dest.mkdir(exist_ok=True, parents=True)
    np.save(dest / (ds + ".npy"), pred)
    (dest / (ds + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    return report["accuracy"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=list(PROFILES))
    p.add_argument("--dataset", choices=list(SIZES))
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--output", type=Path, default=ROOT / "outputs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Fail if any reference ACC differs by more than 1e-6 points",
    )
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--cached",
        action="store_true",
        help="Evaluate existing feature blocks instead of raw images",
    )
    modes.add_argument(
        "--all-views",
        action="store_true",
        help="Encode all four views online for every image",
    )
    a = p.parse_args()
    torch.set_num_threads(3)
    if a.cached and a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(
            0.2, device=torch.device(a.device).index
        )
    targets = (
        json.loads((ROOT / "reference/targets.json").read_text()) if a.verify else None
    )
    failures = []
    for m in [a.model] if a.model else PROFILES:
        net = transform = None
        if not a.cached:
            weight = verify(a.assets, Path("weights") / (m + ".pt"))
            net, transform = encoder(weight, m, a.device)
        scores = []
        for ds in [a.dataset] if a.dataset else SIZES:
            acc = evaluate(a, m, ds, net, transform)
            scores.append(acc)
            print(f"{m} {ds} {acc:.8f}", flush=True)
            if targets and abs(acc - targets[m][ds]) > 1e-6:
                failures.append((m, ds, acc))
        del net
        if len(scores) == 4:
            print(f"{m} Avg. {mean(scores):.4f}", flush=True)
    if failures:
        raise SystemExit(f"Reference mismatch: {failures}")
    if targets:
        print("VERIFIED")


if __name__ == "__main__":
    main()
