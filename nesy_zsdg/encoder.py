"""Frozen CLIP and four-view encoding."""

import torch

from .core import interventions, norm


def encoder(path, name, device):
    import open_clip

    net, _, pre = open_clip.create_model_and_transforms(
        name + "-quickgelu", pretrained=None, precision="fp32"
    )
    state = torch.jit.load(str(path), map_location="cpu").state_dict()
    missing, extra = net.load_state_dict(state, strict=False)
    if missing or set(extra) - {"input_resolution", "context_length", "vocab_size"}:
        raise ValueError(f"Incompatible checkpoint {missing}, {extra}")
    print(f"Loaded CLIP weights: {path}", flush=True)
    return net.eval().requires_grad_(False).to(device), pre


def encode_views(net, pixels, name, dataset):
    return encode_batch(net, interventions(pixels), name, dataset)


def encode_batch(net, views, name, dataset):
    amp = views[0].device.type.startswith("cuda") and (
        name != "ViT-B-16" or dataset == "DomainNet"
    )
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        return torch.stack([norm(net.encode_image(t)) for t in views], 1)
