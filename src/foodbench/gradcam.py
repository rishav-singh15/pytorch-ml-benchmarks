"""Grad-CAM, and two checks on whether its heatmaps mean anything."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def grad_cam(
    model: nn.Module, layer: nn.Module, images: torch.Tensor, targets: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Heatmaps (N, H, W) in [0, 1] for the target classes, and the logits.

    `targets` defaults to each image's predicted class. Must not be called under
    torch.inference_mode, which rules out gradients entirely.
    """
    captured = {}
    hook = layer.register_forward_hook(lambda module, inputs, output: captured.update(a=output))
    model.eval()
    try:
        with torch.enable_grad():
            # In a frozen backbone no parameter requires a gradient, so nothing downstream does
            # either. Asking for the input's gradient makes autograd record the whole path.
            logits = model(images.detach().requires_grad_(True))
            if targets is None:
                targets = logits.argmax(1)
            chosen = logits.gather(1, targets[:, None]).sum()
            gradient = torch.autograd.grad(chosen, captured["a"])[0]
    finally:
        hook.remove()

    activation = captured["a"].detach()
    weights = gradient.mean((2, 3), keepdim=True)
    heatmap = F.relu((weights * activation).sum(1, keepdim=True))
    heatmap = F.interpolate(heatmap, images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    # If every channel argues against the class, the map is zero everywhere and stays zero.
    peak = heatmap.amax((1, 2), keepdim=True)
    heatmap = torch.where(peak > 0, heatmap / peak.clamp_min(1e-12), torch.zeros_like(heatmap))
    return heatmap, logits.detach()


# --- deletion test --------------------------------------------------------------------------


def top_fraction(scores: torch.Tensor, fraction: float) -> torch.Tensor:
    """Boolean masks (N, H, W) covering exactly the top `fraction` of pixels in each map."""
    flat = scores.flatten(1)
    k = round(fraction * flat.shape[1])
    mask = torch.zeros_like(flat, dtype=torch.bool)
    return mask.scatter_(1, flat.topk(k, dim=1).indices, True).view_as(scores)


def moved(masks: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Each mask shifted to a random place, wrapping around the edges.

    This is the fair control for a deletion test. Scattered random pixels cover the same area but
    turn the photo into noise, which can hurt a network for reasons unrelated to the food.
    """
    height, width = masks.shape[-2:]
    shifts = torch.randint(0, height * width, (len(masks),), generator=generator).tolist()
    return torch.stack(
        [mask.roll((s // width, s % width), (0, 1)) for mask, s in zip(masks, shifts, strict=True)]
    )


def deletion_test(
    model: nn.Module,
    layer: nn.Module,
    images: torch.Tensor,
    fill: torch.Tensor,
    fraction: float = 0.2,
    batch_size: int = 32,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """How far does confidence in the predicted class fall when part of the photo is hidden?

    Hides `fraction` of the pixels in three ways: the hottest ones, the same shape moved to a
    random place, and scattered random pixels. Hidden pixels take the color `fill`.
    """
    generator = torch.Generator().manual_seed(seed)
    drops: dict[str, list[torch.Tensor]] = {"heatmap": [], "moved": [], "scattered": []}
    empty = []
    for batch in images.split(batch_size):
        heatmap, logits = grad_cam(model, layer, batch)
        confidence, predicted = logits.softmax(1).max(1)
        hottest = top_fraction(heatmap, fraction)
        noise = torch.rand(heatmap.shape, generator=generator).to(heatmap.device)
        masks = {
            "heatmap": hottest,
            "moved": moved(hottest, generator),
            "scattered": top_fraction(noise, fraction),
        }
        for name, mask in masks.items():
            hidden = torch.where(mask[:, None], fill.view(1, 3, 1, 1).to(batch), batch)
            with torch.inference_mode():
                after = model(hidden).softmax(1).gather(1, predicted[:, None])[:, 0]
            drops[name].append((confidence - after).cpu())
        empty.append((heatmap.amax((1, 2)) == 0).cpu())
    result = {name: torch.cat(parts) for name, parts in drops.items()}
    # An all-zero heatmap has no hottest region, so those images say nothing about the method.
    keep = ~torch.cat(empty)
    return {**{name: values[keep] for name, values in result.items()}, "empty_maps": ~keep}


# --- randomization test ---------------------------------------------------------------------


def rank_correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Spearman correlation between two sets of maps, one value per image.

    Equal values share their average rank. That matters here: heatmaps have large regions of
    exact zeros, and ranking those by position would make any two maps look related. A constant
    map has no ranking at all and gets a correlation of zero.
    """

    def ranks(x: torch.Tensor) -> torch.Tensor:
        flat = x.flatten(1).contiguous()
        ordered = flat.sort(1).values.contiguous()
        smaller = torch.searchsorted(ordered, flat)
        not_larger = torch.searchsorted(ordered, flat, right=True)
        r = (smaller + not_larger).float() / 2
        return F.normalize(r - r.mean(1, keepdim=True), dim=1)

    return (ranks(a) * ranks(b)).sum(1)


def bootstrap_interval(
    values: torch.Tensor, rounds: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and 95% interval, resampling images with replacement."""
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    generator = torch.Generator().manual_seed(seed)
    index = torch.randint(0, len(values), (rounds, len(values)), generator=generator)
    means = values[index].mean(1)
    low, high = torch.quantile(means, torch.tensor([0.025, 0.975])).tolist()
    return values.mean().item(), low, high
