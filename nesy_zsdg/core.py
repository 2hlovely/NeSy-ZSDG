"""Frozen neural proposals, view reliability and attribute comparisons."""

import math

import torch
import torch.nn.functional as F


def route(z, k, q, prior, pair):
    b = k["b"]
    T, K, R, quality, lookup = k["pair"]
    top = prior.topk(2, dim=1)
    a, d = top.indices.unbind(1)
    kk = lookup[a, d]
    has = kk >= 0
    kk = kk.clamp_min(0)
    tt = T[kk]
    keys = K[kk]
    orient = (a == keys[:, 0]).float() * 2 - 1
    s = (z[:, None] * tt).sum(-1)
    m = top.values[:, 0] - top.values[:, 1]
    pairmargin = orient * (s[:, 0] - s[:, 1])
    identity = (z * b["alias"][a]).sum(1) - (z * b["alias"][d]).sum(1)
    correction = pairmargin - identity
    v = torch.einsum("bks,bmks->bmk", q, R[kk]).prod(-1).min(1).values
    gate = has * quality[kk] * torch.exp(-m / 0.02)
    delta = pair * correction * gate * v
    routed = prior.clone()
    routed.scatter_add_(1, a[:, None], delta[:, None] / 2)
    routed.scatter_add_(1, d[:, None], -delta[:, None] / 2)
    return routed


def contrast(z, q, o, v, g):
    A, R, ids, mat, ai, bi, valid, lookup = g
    k = lookup[o, v]
    if (k < 0).any():
        raise ValueError("Missing candidate pair in ontology")
    sign = torch.where(v > o, 1.0, -1.0)
    aa = ai[k]
    bb = bi[k]
    ok = valid[k]
    x = torch.einsum("bvd,bfd->bvf", z, A[aa])
    y = torch.einsum("bvd,bfd->bvf", z, A[bb])
    pos = lambda t: (t / 0.1).tanh().clamp_min(0)
    d = (pos(y) - pos(x)) * sign[:, None, None]
    r = torch.stack([visibility(t, R) for t in adjusted(q)], 1)
    ep = torch.einsum("bd,pdv->bvp", domain_mix(q), mat)[:, :, ids.clamp_min(0)]
    r = r * torch.where(
        (ids >= 0)[None, None, :],
        ep,
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=z.device)[None, :, None],
    )
    w = (
        torch.minimum(
            r.gather(2, aa[:, None, :].expand(-1, 4, -1)),
            r.gather(2, bb[:, None, :].expand(-1, 4, -1)),
        )
        * ok[:, None, :]
    )
    return (d * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-8), w.sum((1, 2)), ok.sum(1)


def mixture_logits(z, base, T, q):
    # Exact normalized prototype mixture: (base + mean factor prototype)/2.
    # q is independently normalized within each factor group.
    B, C = z.shape[0], T.shape[0]
    q = q.reshape(B, 18) / 6
    # Include base with coefficient 1; norm cancels a common factor 1/2.
    coeff = torch.cat([torch.ones(B, 1, device=z.device), q], dim=-1)
    bank = torch.cat([base[:, None, :], T], dim=1)
    logits = (z @ bank.reshape(-1, bank.shape[-1]).T).reshape(B, C, 19)
    gram = torch.einsum("cid,cjd->cij", bank, bank)
    numer = (logits * coeff[:, None, :]).sum(-1)
    denom = torch.einsum("bi,cij,bj->bc", coeff, gram, coeff).clamp_min(1e-8).sqrt()
    return numer / denom


def factor_q(z, b):
    q = (z @ b["D"].T).reshape(len(z), 6, 3).div(0.02).softmax(-1)
    entropy = -(q * q.clamp_min(1e-8).log()).sum(-1) / math.log(3)
    return (1 - entropy[:, :, None]) * q + entropy[:, :, None] / 3


def baseline_score(z, b, db, q):
    alias = z @ b["alias"].T
    fac = mixture_logits(z, b["alias"], b["T"], q)
    base = 0.65 * alias + 0.35 * fac
    raw = (z @ b["T"].flatten(0, 1).T).reshape(len(z), len(b["names"]), 18)
    lp = (raw / 0.01).log_softmax(1)
    mix = torch.logsumexp(
        lp + (q.reshape(len(z), 18) / 6).clamp_min(1e-8).log()[:, None, :], dim=-1
    )
    expert = 0.75 * base + 0.25 * 0.01 * mix
    return 0.65 * expert + 0.35 * (z @ db["mixed"].T)


def style_scores(z, T, D):
    raw = (z @ T.flatten(0, 1).T).reshape(len(z), len(T), 6)
    # Text-only style estimates: independent visual probes and mean class prototypes.
    q1 = (z @ D.T / 0.015).softmax(-1)
    q2 = (raw.mean(1) / 0.015).softmax(-1)
    q = (q1 + q2) / 2
    lp = (raw / 0.01).log_softmax(1)
    adapt = 0.01 * torch.logsumexp(lp + q.clamp_min(1e-8).log()[:, None, :], dim=-1)
    uniform = 0.01 * torch.logsumexp(lp - math.log(6), dim=-1)
    return adapt, uniform, q, raw


def interventions(x):
    """Return normalized RGB, grayscale, blurred and inverted Sobel views."""
    mu = x.new_tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None]
    sd = x.new_tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
    rgb = (x * sd + mu).clamp(0, 1)
    gray = (rgb * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(
        1, keepdim=True
    )
    u = torch.arange(-6, 7, device=x.device, dtype=x.dtype)
    k = (-u.square() / 18).exp()
    k = k / k.sum()
    blur = F.conv2d(
        F.pad(rgb, (6, 6, 0, 0), mode="reflect"),
        k[None, None, None, :].expand(3, 1, 1, 13),
        groups=3,
    )
    blur = F.conv2d(
        F.pad(blur, (0, 0, 6, 6), mode="reflect"),
        k[None, None, :, None].expand(3, 1, 13, 1),
        groups=3,
    )
    sx = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None] / 8
    gy = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), sx.transpose(-1, -2))
    gx = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), sx)
    edge = 1 - (torch.sqrt(gx.square() + gy.square()) / 0.18).clamp(0, 1)
    return [
        x,
        (gray.expand_as(rgb) - mu) / sd,
        (blur - mu) / sd,
        (edge.expand_as(rgb) - mu) / sd,
    ]


def adjusted(q):
    """Propagate each view transformation to the six factor distributions."""
    # Factor order: color, texture, shape, abstraction, structure, context.
    a = q.clone()
    a[:, 0] = a.new_tensor([0, 0, 1])
    b = q.clone()
    b[:, 1] = 0.25 * q[:, 1] + 0.75 * b.new_tensor([0, 0.35, 0.65])
    c = a.clone()
    c[:, 1] = c.new_tensor([0, 0, 1])
    c[:, 3] = 0.5 * q[:, 3] + 0.5 * c.new_tensor([0, 1, 0])
    c[:, 4] = 0.75 * q[:, 4] + 0.25 * c.new_tensor([0, 1, 0])
    return [q, a, b, c]


def visibility(q, R, mode="product"):
    # q indexes samples, factors and states. R indexes factors, states and attributes.
    r = torch.einsum("bkl,kla->bka", q, R).clamp(0, 1)
    if mode == "product":
        return r.prod(1)
    if mode == "geometric":
        return r.clamp_min(1e-8).log().mean(1).exp()
    if mode == "mean":
        return r.mean(1)
    raise ValueError(mode)


def domain_mix(q):
    """Estimate mixture weights for the four synthetic probe conditions."""
    # Allocate mass to occlusion, outline and monochrome in that order.
    occ = q[:, 4, 2] + 0.5 * q[:, 4, 1]
    outline = (q[:, 3, 2] + 0.5 * q[:, 3, 1]) * (1 - occ)
    mono = q[:, 0, 2] * (1 - occ - outline)
    app = (1 - occ - outline - mono).clamp_min(0)
    return torch.stack([app, mono, outline, occ], 1)


def norm(x):
    return F.normalize(x.float(), dim=-1)
