"""Compile CLIP prototypes, contrast pairs and a domain-conditioned fact graph."""

import collections
import itertools
import json
import re

import torch
import torch.nn.functional as F


def normalize(x):
    return F.normalize(x, dim=-1)


def description_bank(encode, names, alias, descriptions, high_precision=False):
    groups = []
    ids = []
    for i, name in enumerate(names):
        for text in descriptions[i]:
            groups.append(
                [
                    f"an image of a {name}, {text}",
                    f"a depiction of a {name}, showing {text}",
                ]
            )
            ids.append(i)
    features = encode(groups)
    idx = torch.tensor(ids, device=alias.device)
    logits = features @ alias.T
    own = logits.gather(1, idx[:, None]).squeeze(1)
    margin = own - logits.scatter(1, idx[:, None], -torch.inf).max(1).values
    weights = torch.zeros_like(margin)
    for i in range(len(names)):
        mask = idx == i
        weights[mask] = 0.5 / int(mask.sum()) + 0.5 * torch.softmax(
            margin[mask] / 0.03, dim=0
        )
    if high_precision:
        # Reduce each contiguous description group in FP64. Round the pooled
        # vector to CLIP precision before computing its norm in FP64.
        rows = features * weights[:, None]
        groups = rows.split([len(group) for group in descriptions])
        pooled = torch.stack([group.double().sum(0) for group in groups]).float()
        mean = normalize(pooled.double()).float()
        return {"mixed": normalize(0.6 * alias + 0.4 * mean)}
    # CUDA atomic additions can accumulate in different orders. Average
    # equivalent fixed-order reductions to limit rounding drift in FP32.
    rows = (features * weights[:, None]).cpu()
    owners = idx.cpu()
    indices = list(range(len(rows)))
    orders = (
        indices,
        indices[::-1],
        sorted(indices, key=lambda i: i % 2),
        sorted(indices, key=lambda i: i % 4),
        weights.argsort(stable=True).tolist(),
        weights.argsort(descending=True, stable=True).tolist(),
    )
    estimates = []
    for order in orders:
        pooled = torch.zeros_like(alias, device="cpu")
        pooled.index_add_(0, owners[order], rows[order])
        mean = normalize(pooled.to(alias.device))
        estimates.append(normalize(0.6 * alias + 0.4 * mean))
    return {"mixed": torch.stack(estimates).double().mean(0).float()}


def contrasts(encode, names, alias, source):
    device = alias.device
    retention = torch.tensor(source["retention"], device=device)
    broad = source["structural"]
    base = retention[:, :, broad].mean(-1) if broad else torch.ones(6, 3, device=device)
    keys = []
    groups = []
    rules = []
    for row in source["pairs"]:
        keys.append(row["classes"])
        for i, phrase in zip(row["classes"], row["phrases"]):
            groups.append(
                [
                    f"an image of a {names[i]} with {phrase}",
                    f"a depiction of a {names[i]}, showing {phrase}",
                ]
            )
        attrs = row["attributes"]
        rules.append(
            torch.stack(
                [retention[:, :, a].mean(-1) for a in attrs] if attrs else [base, base]
            )
        )
    features = encode(groups).reshape(-1, 2, alias.shape[-1])
    pairs = torch.tensor(keys, device=device)
    margin = (features * alias[pairs]).sum(-1) - (features * alias[pairs.flip(1)]).sum(
        -1
    )
    quality = (margin.min(-1).values / 0.05).clamp(0, 1)
    lookup = torch.full((len(names), len(names)), -1, device=device, dtype=torch.long)
    lookup[pairs[:, 0], pairs[:, 1]] = torch.arange(len(keys), device=device)
    lookup[pairs[:, 1], pairs[:, 0]] = torch.arange(len(keys), device=device)
    return features, pairs, torch.stack(rules), quality, lookup


def graph_bank(encode, ontology, cal, device):
    facts = [
        a
        for a in ontology["assertions"]
        if not a["generic"] and not a["scope_mismatch"]
    ]
    phrases = sorted({a["phrase"] for a in facts})
    index = {s: i for i, s in enumerate(phrases)}
    texts = encode(
        [[f"an image showing {p}", f"a depiction showing {p}"] for p in phrases]
    )
    neutral = encode([["an image of an object", "a depiction of an object"]])[0]
    A = normalize(texts - neutral)[[index[f["phrase"]] for f in facts]]
    R = (
        torch.tensor([f["retention"] for f in facts], device=device)
        .permute(1, 2, 0)
        .contiguous()
    )
    C = len(ontology["classes"])
    PRED = cal["predicates"]
    DOM = cal["domains"]
    fs = facts
    pairkeys = itertools.combinations(range(C), 2)
    dev = device
    by = collections.defaultdict(list)
    for i, f in enumerate(fs):
        by[f["class_id"]].append(i)
    for c in by:
        by[c] = sorted(
            by[c], key=lambda i: (-fs[i]["ranking_prior"], fs[i]["assertion_id"])
        )[:8]
    cos = (A @ A.T).cpu().numpy()
    lookup = torch.full((C, C), -1, dtype=torch.long, device=dev)
    a = []
    h = []
    mask = []
    for i, j in pairkeys:
        options = []
        for u in by[i]:
            for v in by[j]:
                f, g = fs[u], fs[v]
                same = f["axis"] == g["axis"]
                role = f["role"] not in (None, "whole") and f["role"] == g["role"]
                if f["type"] != g["type"] or not (same or role):
                    continue
                if (
                    f["group_id"] == g["group_id"]
                    or f["phrase"].lower() == g["phrase"].lower()
                    or cos[u, v] > 0.9
                ):
                    continue
                quality = (
                    2 * same
                    + role
                    + 0.25 * (f["ranking_prior"] + g["ranking_prior"])
                    - 0.25 * abs(float(cos[u, v]) - 0.4)
                )
                options.append((quality, u, v))
        opts = []
        us = set()
        vs = set()
        for _, u, v in sorted(options, reverse=True):
            if u in us or v in vs:
                continue
            opts.append((u, v))
            us.add(u)
            vs.add(v)
            if len(opts) == 3:
                break
        k = len(a)
        lookup[i, j] = lookup[j, i] = k
        n = len(opts)
        opts += [(0, 0)] * (3 - n)
        a.append([u for u, v in opts])
        h.append([v for u, v in opts])
        mask.append([1] * n + [0] * (3 - n))
    ai = torch.tensor(a, device=dev)
    bi = torch.tensor(h, device=dev)
    valid = torch.tensor(mask, device=dev, dtype=torch.bool)
    ids = torch.tensor(
        [PRED.index(predicate(f)) if predicate(f) else -1 for f in fs], device=dev
    )
    mat = torch.tensor([[cal["rules"][p][d] for d in DOM] for p in PRED], device=dev)
    return A, R, ids, mat, ai, bi, valid, lookup


def predicate(f):
    t, p = f["type"], f["phrase"].lower()
    if t == "Color":
        return "color"
    if t in ("Contour", "Shape") and re.search(
        r"round|circular|square|rectangl|silhouette|contour", p
    ):
        return "shape"
    if t in ("Pattern", "Texture") and re.search(r"strip|dot|spot|check", p):
        return "texture"
    if t == "Proportion" and re.search(r"wide|width|tall|height|long|length", p):
        return "proportion"
    if t in (
        "BodyPart",
        "PartConfiguration",
        "PartRelation",
        "Structural",
    ) and re.search(r"\b(two|three|2|3)\b", p):
        return "count"
    if t in (
        "BodyPart",
        "PartConfiguration",
        "PartRelation",
        "Structural",
    ) and re.search(r"\b(above|below|beneath|atop|on top)\b", p):
        return "relation"
    return None


@torch.inference_mode()
def compile_bank(model, tokenizer, name, ds, source, device):
    from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES

    def encode(groups):
        prompts = [s for group in groups for s in group]
        parts = []
        for start in range(0, len(prompts), 128):
            tokens = tokenizer(prompts[start : start + 128]).to(device)
            parts.append(normalize(model.encode_text(tokens).float()))
        chunks = torch.cat(parts).split([len(g) for g in groups])
        return normalize(torch.stack([x.mean(0) for x in chunks]))

    def read(path):
        return json.loads((source / path).read_text())

    ontology = read(f"ontology/{ds}.json")
    info = read(f"inputs/{ds}.json")
    templates = read("inputs/templates.json")
    names = [c["resolved_name"] for c in ontology["classes"]]
    count = len(names)

    def standard(labels):
        return encode([[t(n) for t in OPENAI_IMAGENET_TEMPLATES] for n in labels])

    alias = standard(names)
    states = encode(
        [
            [t.format(n) for t in st]
            for n in names
            for states in templates["states"]
            for st in states
        ]
    ).reshape(count, 18, -1)
    probes = encode(
        [
            [f"an image with {p}", f"a visual depiction with {p}"]
            for states in ontology["factors"].values()
            for _, p in states
        ]
    )
    b = {"names": names, "alias": alias, "T": states, "D": probes}
    if name != "ViT-B-16":
        labels = [
            re.sub(
                r"(?<=[a-z])(?=[A-Z])", " ", c["display_name"].replace("_", " ")
            ).lower()
            for c in ontology["classes"]
        ]
        b["std"] = standard(labels)
    db = description_bank(
        encode, names, alias, info["descriptions"], high_precision=name == "ViT-B-16"
    )
    pair = contrasts(encode, names, alias, info)
    T = encode(
        [[t.format(n) for t in ts] for n in names for _, ts in templates["styles"]]
    ).reshape(count, 6, -1)
    D = encode([[f"an image with {p}" for p in pp] for pp in templates["probes"]])
    graph = graph_bank(encode, ontology, read("inputs/visibility.json"), device)
    return {"b": b, "db": db, "T": T, "D": D, "pair": pair, "graph": graph}
