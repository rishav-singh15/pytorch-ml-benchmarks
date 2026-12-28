import pytest
import torch

from foodbench.gradcam import (
    bootstrap_interval,
    deletion_test,
    grad_cam,
    moved,
    rank_correlation,
    top_fraction,
)
from foodbench.models import AdvancedFoodCNN, Classifier, FrozenBackbone, effnet_frozen


def models_and_layers():
    scratch = Classifier(AdvancedFoodCNN())
    frozen = effnet_frozen(pretrained=False)
    return {
        "scratch": (scratch, scratch.net.layer4),
        "frozen": (frozen, frozen.net.backbone.features[-1]),
    }


@pytest.mark.parametrize("name", ["scratch", "frozen"])
def test_heatmaps_are_between_zero_and_one(name):
    model, layer = models_and_layers()[name]
    images = torch.rand(4, 3, 96, 96)
    heatmaps, logits = grad_cam(model, layer, images)
    assert heatmaps.shape == (4, 96, 96) and logits.shape == (4, 3)
    assert torch.isfinite(heatmaps).all()
    assert heatmaps.min() >= 0 and heatmaps.max() <= 1
    assert not layer._forward_hooks


def test_heatmap_finds_the_only_informative_region():
    """A network that only looks at brightness should point at the bright square."""

    class Brightness(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.avg_pool2d(x.mean(1, keepdim=True), 8)

    backbone = torch.nn.Sequential(Brightness(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    model = FrozenBackbone(backbone, feature_dim=1)
    with torch.no_grad():
        model.classifier[1].weight.copy_(torch.tensor([[1.0], [0.0], [0.0]]))
    images = torch.zeros(1, 3, 64, 64)
    images[:, :, 40:56, 8:24] = 1
    heatmap, _ = grad_cam(model, backbone[0], images, torch.tensor([0]))
    row, column = divmod(heatmap[0].argmax().item(), 64)
    assert 40 <= row < 56 and 8 <= column < 24

    # For a class that brightness counts against, the map is empty and must not turn into NaN.
    with torch.no_grad():
        model.classifier[1].weight.copy_(torch.tensor([[-1.0], [0.0], [0.0]]))
    empty, _ = grad_cam(model, backbone[0], images, torch.tensor([0]))
    assert empty.abs().max() == 0


def test_masks_cover_the_same_area():
    scores = torch.rand(5, 40, 40)
    masks = top_fraction(scores, 0.2)
    assert (masks.flatten(1).sum(1) == 320).all()
    assert scores[0][masks[0]].min() >= scores[0][~masks[0]].max()
    shifted = moved(masks, torch.Generator().manual_seed(0))
    assert (shifted.flatten(1).sum(1) == 320).all()
    assert not torch.equal(shifted, masks)


def test_deletion_test_reports_every_image():
    model, layer = models_and_layers()["scratch"]
    images = torch.rand(6, 3, 64, 64)
    drops = deletion_test(model, layer, images, fill=torch.tensor([0.5, 0.5, 0.5]), batch_size=4)
    kept = 6 - int(drops["empty_maps"].sum())
    assert {len(drops[name]) for name in ("heatmap", "moved", "scattered")} == {kept}


def test_rank_correlation():
    a = torch.rand(3, 16, 16)
    assert torch.allclose(rank_correlation(a, a), torch.ones(3))
    assert torch.allclose(rank_correlation(a, -a), -torch.ones(3))
    assert rank_correlation(torch.rand(50, 32, 32), torch.rand(50, 32, 32)).abs().mean() < 0.1


def test_shared_zeros_do_not_count_as_agreement():
    """Two hot spots in different corners, zero everywhere else: the maps disagree."""
    a, b = torch.zeros(1, 20, 20), torch.zeros(1, 20, 20)
    a[:, :5, :5] = torch.rand(5, 5) + 0.1
    b[:, 15:, 15:] = torch.rand(5, 5) + 0.1
    assert rank_correlation(a, b).item() < 0
    assert rank_correlation(a, torch.zeros(1, 20, 20)).item() == 0
    # The average ranks are (1.5, 1.5, 3) and (1, 2.5, 2.5); their Pearson correlation is 0.5.
    x, y = torch.tensor([[[0.0, 0.0, 1.0]]]), torch.tensor([[[0.0, 2.0, 2.0]]])
    assert rank_correlation(x, y).item() == pytest.approx(0.5)


def test_bootstrap_interval_contains_the_mean():
    values = torch.randn(200) + 1
    mean, low, high = bootstrap_interval(values)
    assert low < mean < high
    assert high - low == pytest.approx(2 * 1.96 / 200**0.5, rel=0.2)
