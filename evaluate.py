"""Evaluate NeSy-ZSDG on one configuration or the full matrix. Labels enter only after prediction."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from nesy_zsdg.model import PROFILES, Predictor, load_bank
from prepare_ontology import digest, verify

ROOT = Path(__file__).resolve().parent
SIZES = {"PACS": 9991, "VLCS": 10729, "OfficeHome": 15588, "DomainNet": 596006}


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
def evaluate(assets, model, ds, device, output):
    predictor = Predictor(load_bank(assets, model, ds, device), model, ds)
    parts = []
    for x, v, ids in blocks(assets / model / ds, device):
        parts.append(predictor.predict(x, v, ids).cpu().numpy())
    pred = np.concatenate(parts)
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
    a = p.parse_args()
    torch.set_num_threads(3)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.2, device=torch.device(a.device).index)
    targets = (
        json.loads((ROOT / "reference/targets.json").read_text()) if a.verify else None
    )
    failures = []
    for m in [a.model] if a.model else PROFILES:
        scores = []
        for ds in [a.dataset] if a.dataset else SIZES:
            acc = evaluate(a.assets, m, ds, a.device, a.output)
            scores.append(acc)
            print(f"{m} {ds} {acc:.8f}", flush=True)
            if targets and abs(acc - targets[m][ds]) > 1e-6:
                failures.append((m, ds, acc))
        if len(scores) == 4:
            print(f"{m} Avg. {mean(scores):.4f}", flush=True)
    if failures:
        raise SystemExit(f"Reference mismatch: {failures}")
    if targets:
        print("VERIFIED")


if __name__ == "__main__":
    main()
