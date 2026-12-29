"""Inference on frozen embeddings. No target labels or domain IDs are required."""

import json
from copy import deepcopy
from pathlib import Path

import torch

from .core import (
    adjusted,
    baseline_score,
    contrast,
    factor_q,
    norm,
    route,
    style_scores,
)

PROFILES = json.loads(Path(__file__).with_name("profiles.json").read_text())


def load_bank(assets, model, dataset, device):
    return torch.load(
        Path(assets) / model / dataset / "bank.pt",
        map_location=device,
        weights_only=True,
    )


def facts(z, k, o, u):
    """Score matched attributes using visibility weights across the supplied views."""
    A, R, _, _, ai, bi, valid, lookup = k["graph"]
    idx = lookup[o, u]
    aa, bb = ai[idx], bi[idx]
    ok = valid[idx] & (idx >= 0)[:, None]
    sign = torch.where(o < u, 1.0, -1.0)[:, None, None]
    q = factor_q(z[:, 0], k["b"])
    adj = torch.stack(adjusted(q), 1)

    def vis(ix):
        return (
            torch.einsum("bvkl,bakl->bvak", adj, R.permute(2, 0, 1)[ix])
            .clamp(0, 1)
            .prod(-1)
        )

    wt = torch.minimum(vis(aa), vis(bb)) * ok[:, None, :]
    diff = torch.einsum("bvd,bad->bva", z, A[aa] - A[bb]) * sign

    def vote(r):
        return (r * diff).sum((1, 2)) / r.sum((1, 2)).clamp_min(1e-6)

    return (
        vote(wt),
        vote(wt[:, :1].expand_as(wt) * wt.new_tensor([1, 0, 0, 0])[None, :, None]),
        vote(ok[:, None, :].float().expand_as(wt)),
    )


def neighbors(k):
    b = k["b"]
    a = b["alias"]
    d = k["db"]["mixed"]
    x = norm(0.5 * a + 0.5 * d)
    sim = x @ x.T
    sim.fill_diagonal_(-10)
    val, ix = sim.topk(min(5, len(x) - 2), 1)
    local = norm(x[ix].mean(1))
    stats = torch.stack([val.mean(1), (d * a).sum(1)], 1)
    return local, (stats - stats.mean(0)) / stats.std(0).clamp_min(0.001) * 0.01


def evidence(z, k, o, u, context):
    """Evidence has the sign of the first candidate minus the second."""
    b = k["b"]
    fact, orig, flat = facts(z, k, o, u)
    x = z[:, 0]
    a = b["alias"][o] - b["alias"][u]
    d = k["db"]["mixed"][o] - k["db"]["mixed"][u]

    def dot(x, t):
        return (x * t).sum(-1)

    alias = dot(x, a)
    q = factor_q(x, b)
    raw = torch.einsum("bd,bkd->bk", x, b["T"][o] - b["T"][u])
    state = (raw * q.flatten(1)).sum(1) / 6 - alias
    factors = (raw.reshape(-1, 6, 3) * q).sum(-1)
    T, K, R, quality, lookup = k["pair"]
    idx = lookup[o, u]
    direction = torch.where(K[idx, 0] == o, 1.0, -1.0)
    residual = dot(x, T[idx, 0] - T[idx, 1]) * direction - alias
    vis = torch.einsum("bks,bmks->bmk", q, R[idx]).prod(-1).min(1).values
    pair = residual * vis * quality[idx] * (idx >= 0)
    probes = b["D"]
    prior = norm(probes.mean(0, keepdim=True))
    vocabulary = norm(b["alias"].mean(0, keepdim=True))
    midpoint = (b["alias"][o] + b["alias"][u]) / 2
    local, stats = context
    scores = dot(z, a[:, None])
    sd = torch.einsum("bvd,cd->bvc", z, b["alias"]).std(2).clamp_min(0.003)
    result = dict(
        fact=fact,
        original_fact=orig,
        flat=flat,
        description=dot(x, d) - alias,
        state=state,
        pair=pair,
        condition_prior=dot(prior, a),
        vocabulary_prior=dot(vocabulary, a),
        condition_shift=dot(norm(q.flatten(1) @ probes) - prior, a),
        description_prior=dot(prior, d - a),
        description_vocabulary=dot(vocabulary, d - a),
        description_midpoint=dot(midpoint, d - a),
        surface_structure=factors[:, :2].mean(1) - factors[:, 2:5].mean(1),
        neighbor_views=dot(z, (local[o] - local[u])[:, None]).mean(1),
        density=stats[o, 0] - stats[u, 0],
        desc_alignment=stats[o, 1] - stats[u, 1],
        gray=scores[:, 1] - scores[:, 0],
        multi_desc=(dot(z, d[:, None]) - scores).mean(1),
        alias_dispersion=(scores / sd).mean(1) * sd[:, 0] - scores.mean(1),
    )
    if "std" in b:
        result["std_alias"] = dot(x, b["std"][o] - b["std"][u]) - alias
    return {key: value.double() for key, value in result.items()}


def decide(gap, e, cfg):
    """Keep the original gap for eligibility tests, including after a reversal."""
    kind, p = cfg["reasoning"]
    fact, orig = e["fact"], e["original_fact"]
    if kind == "A":
        signed = gap + sum(
            e[key] * c
            for key, c in zip(
                ["fact", "original_fact", "flat", "description", "state", "pair"], p
            )
        )
    elif kind == "G":
        D, S, H, mode = p
        change = D * e["description"] + S * e["state"]
        signed = gap + change
        if mode == 1:
            signed = torch.where((orig < 0) & (fact < 0), signed, gap)
        elif mode == 2:
            signed = torch.where((orig > 0) & (fact > 0), gap, signed)
        elif mode == 4:
            signed = signed + torch.where(
                (orig < 0) & (fact < 0) & (change < 0), 0.075 * fact, 0.0
            )
        elif mode != 0:
            raise ValueError(mode)
        signed = torch.where(gap <= H, signed, gap)
    else:
        raise ValueError(kind)
    for group in ["center", "neighbors"]:
        signed = signed + sum((gap <= h) * e[key] * c for key, c, h in cfg[group])
    return signed


class Predictor:
    """Use a private copy of the default profile for this backbone and dataset."""

    def __init__(self, bank, model, dataset):
        self.k = bank
        self.dataset = dataset
        self.cfg = deepcopy(PROFILES[model][dataset])
        self.bs = 128 if model == "ViT-B-16" else 256
        self.context = neighbors(bank)

    def scores(self, x, style, pair):
        k = self.k
        parts = []
        for z in x.split(self.bs):
            q = factor_q(z, k["b"])
            base = baseline_score(z, k["b"], k["db"], q)
            adapt = style_scores(z, k["T"], k["D"])[0]
            parts.append((1 - style) * route(z, k, q, base, pair) + style * adapt)
        return torch.cat(parts)

    def eligible(self, x):
        if self.dataset == "DomainNet":
            return torch.arange(len(x), device=x.device)
        top = self.scores(x, 0.35, 0.25).topk(2, 1).values
        return torch.where(top[:, 0] - top[:, 1] <= 0.03)[0]

    @torch.inference_mode()
    def predict(self, x, views, ids=None):
        """x is [N,D]. Supply all [N,3,D] views or just the eligible rows with ids."""
        cfg = self.cfg
        expected = self.eligible(x)
        if ids is None:
            ids = expected
            views = views[ids]
        elif not torch.equal(expected, ids):
            raise ValueError("Cached view rows do not match the frozen reference gate")
        if views.shape != (len(ids), 3, x.shape[1]):
            raise ValueError("Invalid view tensor")
        s = self.scores(torch.cat([x, views.flatten(0, 1)]), cfg["style"], cfg["pair"])
        return self.finish(x, views, ids, s[: len(x)].clone(), s[len(x) :])

    @torch.inference_mode()
    def predict_online(self, x, encode_extra):
        """Request extra views only for rows that can use them."""
        cfg = self.cfg
        scores = self.scores(x, cfg["style"], cfg["pair"])
        if self.dataset == "DomainNet":
            top = scores.topk(2, 1).values
            # Both fusion and subsequent reasoning must be inactive to skip a row.
            ids = torch.where(top[:, 0] - top[:, 1] <= max(cfg["gate"], 0.03))[0]
        else:
            ids = self.eligible(x)
        if not len(ids):
            return (
                scores.topk(2, 1).indices[:, 0]
                if self.dataset == "DomainNet"
                else scores.argmax(1)
            )
        views = encode_extra(ids)
        extra = self.scores(views.flatten(0, 1), cfg["style"], cfg["pair"])
        return self.finish(x, views, ids, scores, extra)

    def finish(self, x, views, ids, scores, extra):
        cfg = self.cfg
        k = self.k
        if not len(ids):
            return scores.argmax(1)
        a = scores[ids].topk(2, 1)
        use = a.values[:, 0] - a.values[:, 1] <= cfg["gate"]
        mix = cfg["weights"]
        fused = scores[ids] * mix[0]
        vs = extra.reshape(len(ids), 3, -1)
        for i in range(3):
            fused.add_(vs[:, i], alpha=mix[i + 1])
        old = a.indices[:, 0]
        alt = fused.argmax(1)
        guard, minimum = cfg["guard"]
        if guard > -2:
            for ix in torch.where(use & (old != alt))[0].split(256):
                if not len(ix):
                    continue
                z = torch.cat([x[ids[ix], None], views[ix]], 1)
                e, m, n = contrast(
                    z, factor_q(z[:, 0], k["b"]), old[ix], alt[ix], k["graph"]
                )
                use[ix] &= ~((e < guard) & (m > 0) & (n >= minimum))
        scores[ids[use]] = fused[use]
        top = scores.topk(2, 1)
        gap = top.values[:, 0] - top.values[:, 1]
        o, u = top.indices.unbind(1)
        pred = o.clone()
        for ix in torch.where(gap[ids] <= 0.03)[0].split(512):
            if not len(ix):
                continue
            j = ids[ix]
            z = torch.cat([x[j, None], views[ix]], 1)
            e = evidence(z, k, o[j], u[j], self.context)
            signed = decide(gap[j].double(), e, cfg)
            pred[j] = torch.where(signed < 0, u[j], o[j])
        return pred
