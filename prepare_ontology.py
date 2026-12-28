"""Build NeSy-ZSDG text and reasoning banks from ontology data and public CLIP weights."""

import argparse
import hashlib
from pathlib import Path

import torch

from nesy_zsdg.compiler import compile_bank
from nesy_zsdg.encoder import encoder
from nesy_zsdg.model import PROFILES

ROOT = Path(__file__).resolve().parent
HASHES = {
    Path(name).relative_to(Path(name).parts[0]): digest
    for digest, name in (
        line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines()
    )
}


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def verify(root, rel):
    path = root / rel
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    if digest(path) != HASHES[rel]:
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def verify_bank(assets, name, ds):
    path = assets / name / ds / "bank.pt"
    checksum = path.with_suffix(".sha256")
    if (
        not checksum.exists()
        or not path.exists()
        or digest(path) != checksum.read_text().strip()
    ):
        raise ValueError(
            f"Missing or damaged bank: {path}. Run prepare_ontology.py --model {name} --dataset {ds}"
        )
    return path


def save_bank(bank, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    from torch.utils._pytree import tree_map

    cpu = tree_map(lambda x: x.cpu() if torch.is_tensor(x) else x, bank)
    torch.save(cpu, tmp)
    tmp.replace(path)
    path.with_suffix(".sha256").write_text(digest(path) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "assets")
    parser.add_argument("--model", choices=list(PROFILES))
    parser.add_argument("--dataset", choices=list(PROFILES["RN50"]))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    import open_clip

    torch.set_num_threads(3)
    names = [args.model] if args.model else list(PROFILES)
    datasets = [args.dataset] if args.dataset else list(PROFILES["RN50"])
    source = ROOT / "resources"
    for rel in HASHES:
        if rel.parts[0] in ("inputs", "ontology") and (
            rel.stem in datasets or rel.stem in ("templates", "visibility")
        ):
            verify(source, rel)
    for name in names:
        weights = verify(args.assets, Path("weights") / (name + ".pt"))
        model, _ = encoder(weights, name, args.device)
        model.visual.cpu()
        tok = open_clip.get_tokenizer(name + "-quickgelu")
        for ds in datasets:
            rel = Path(name) / ds / "bank.pt"
            bank = compile_bank(model, tok, name, ds, source, args.device)
            save_bank(bank, args.assets / rel)
            print("Compiled", name, ds, flush=True)
            del bank
        del model


if __name__ == "__main__":
    main()
