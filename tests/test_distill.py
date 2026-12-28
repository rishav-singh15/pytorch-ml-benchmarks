import pytest
import torch
import torch.nn.functional as F

from foodbench import engine
from foodbench.distill import DistillationTask, choose_teacher, distillation_kl, student_loss
from foodbench.models import AdvancedFoodCNN, Classifier, TinyFoodCNN


def test_kl_is_zero_when_student_equals_teacher():
    logits = torch.randn(16, 3)
    assert distillation_kl(logits, logits, temperature=4.0).item() == pytest.approx(0, abs=1e-6)
    assert distillation_kl(logits, logits + 5, 4.0).item() == pytest.approx(0, abs=1e-6)
    assert distillation_kl(logits, logits.flip(1), 4.0) > 0.01


def test_kl_direction_and_scale():
    student, teacher = torch.randn(8, 3), torch.randn(8, 3)
    p, q = (student / 2).softmax(1), (teacher / 2).softmax(1)
    expected = 4 * (q * (q / p).log()).sum(1).mean()
    assert distillation_kl(student, teacher, 2.0).item() == pytest.approx(expected.item(), abs=1e-5)


def test_loss_terms_apply_to_the_right_images():
    student, teacher = torch.randn(10, 3), torch.randn(10, 3)
    labels = torch.tensor([0, 1, 2, 0])  # the first four images have labels, the other six do not
    soft = distillation_kl(student, teacher, 4.0, reduction="sum")
    hard = F.cross_entropy(student[:4], labels, reduction="sum")
    expected = (0.7 * soft + 0.3 * hard) / 10
    assert torch.allclose(student_loss(student, teacher, labels, 0.7, 4.0), expected)
    assert torch.allclose(
        student_loss(student[:4], None, labels, 0.0, 4.0), F.cross_entropy(student[:4], labels)
    )


@pytest.mark.parametrize(("alpha", "extra"), [(0.0, 0), (0.7, 0), (0.7, 16)])
def test_every_student_gets_the_same_number_of_steps(food, config, alpha, extra):
    settings = {
        **config,
        "alpha": alpha,
        "temperature": 4.0,
        "steps_per_epoch": 6,
        "unlabelled_batch": extra,
    }
    teacher = Classifier(AdvancedFoodCNN(), input_size=48) if alpha else None
    task = DistillationTask(food, settings, teacher)
    result = engine.fit(
        Classifier(TinyFoodCNN()), task, settings, seed=0, device=torch.device("cpu")
    )
    assert result.optimizer_steps == 2 * 6


def test_the_teacher_sees_the_same_view_and_is_not_trained(food, config):
    settings = {
        **config,
        "alpha": 0.7,
        "temperature": 4.0,
        "steps_per_epoch": 1,
        "unlabelled_batch": 4,
    }
    seen = []

    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Classifier(TinyFoodCNN())

        def forward(self, x):
            seen.append(x)
            return self.inner(x)

    teacher, student = Recorder(), Recorder()
    task = DistillationTask(food, settings, teacher)
    batch = next(task.batches(torch.Generator().manual_seed(0)))
    task.loss(student, batch).backward()
    assert len(seen) == 2 and seen[0] is seen[1]
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is not None for p in student.parameters())


def test_teacher_choice_ignores_test_accuracy():
    def run(seed, val, test, loss=0.3):
        return {"seed": seed, "val_accuracy": val, "val_loss": loss, "test_accuracy": test}

    runs = {
        "effnet_frozen": [run(0, 0.90, 0.99), run(1, 0.92, 0.99)],
        "dinov3_linear": [run(0, 0.95, 0.10), run(1, 0.95, 0.10, loss=0.2)],
    }
    assert choose_teacher(runs) == ("dinov3_linear", 1)
    assert choose_teacher({"effnet_frozen": runs["effnet_frozen"]}) == ("effnet_frozen", 1)
    with pytest.raises(LookupError):
        choose_teacher({})
