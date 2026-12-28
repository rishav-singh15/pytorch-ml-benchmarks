import pytest
import torch

from foodbench import models
from foodbench.engine import SupervisedTask, fit, make_views
from foodbench.simclr import SimCLR, finetune_model, linear_probe_model

BUILDERS = {
    "food0": (lambda: models.Classifier(models.Food0()), 224),
    "resnet": (lambda: models.Classifier(models.AdvancedFoodCNN()), 224),
    "student": (lambda: models.Classifier(models.TinyFoodCNN()), 160),
    "effnet": (lambda: models.effnet_frozen(pretrained=False), 224),
    "dinov3": (lambda: models.dinov3_frozen(pretrained=False), 224),
}


@pytest.mark.parametrize("name", BUILDERS)
def test_output_shape(name):
    build, size = BUILDERS[name]
    with torch.inference_mode():
        assert build().eval()(torch.rand(2, 3, size, size)).shape == (2, 3)


def test_student_is_small():
    assert models.count_parameters(models.TinyFoodCNN()) < 500_000


def test_most_of_food0_is_one_linear_layer():
    net = models.Food0()
    share = models.count_parameters(net.classifier[1]) / models.count_parameters(net)
    assert models.count_parameters(net) > 25_000_000
    assert share > 0.98


def test_frozen_backbone_does_not_change_during_training(food, config):
    model = models.effnet_frozen(pretrained=False)
    backbone = model.net.backbone
    batchnorm = [m for m in backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    before = {k: v.clone() for k, v in backbone.state_dict().items()}
    head = model.net.classifier[1].weight.detach().clone()

    task = SupervisedTask(food.train, food.val, config["batch_size"], *make_views(config))
    fit(model, task, config, seed=0, device=torch.device("cpu"))

    after = backbone.state_dict()
    assert batchnorm and all(torch.equal(before[k], after[k]) for k in before)
    assert not torch.equal(head, model.net.classifier[1].weight)


def test_simclr_weights_carry_over():
    encoder = SimCLR().encoder
    weights = encoder.state_dict()
    tuned, probe = finetune_model(weights), linear_probe_model(weights)
    stem = encoder.net.prep[0].weight
    assert torch.equal(tuned.net.prep[0].weight, stem)
    assert torch.equal(probe.net.backbone.prep[0].weight, stem)
    assert not any(p.requires_grad for p in probe.net.backbone.parameters())
    assert all(p.requires_grad for p in tuned.parameters())
