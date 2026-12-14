
import torch

from ultralytics.models.utils.loss import InfoNCELoss


torch.manual_seed(42)

criterion = InfoNCELoss(temperature=0.07)


def test_infonce(
    name,
    labels,
    num_background,
    expect_positive=True
):

    labels = torch.tensor(
        labels,
        dtype=torch.long
    )

    foreground = torch.randn(
        len(labels),
        256,
        requires_grad=True
    )

    background = torch.randn(
        num_background,
        256,
        requires_grad=True
    )

    loss = criterion(
        foreground,
        background,
        labels
    )

    loss.backward()

    assert torch.isfinite(loss)

    assert foreground.grad is not None

    assert torch.isfinite(
        foreground.grad
    ).all()

    if expect_positive:

        assert loss.item() > 0

        assert foreground.grad.norm() > 0

        if num_background > 0:

            assert background.grad is not None

            assert torch.isfinite(
                background.grad
            ).all()

            assert background.grad.norm() > 0

    else:

        assert loss.item() == 0

    print(
        f"{name}: "
        f"Loss={loss.item():.6f}, "
        f"Gradient="
        f"{foreground.grad.norm().item():.6f}, "
        f"PASSED"
    )


# Single-class dataset: DUT-Anti-UAV
test_infonce(
    "Single class",
    [0] * 16,
    1024
)

# Two-class dataset
test_infonce(
    "Two classes",
    [0, 0, 1, 1] * 4,
    1024
)

# Three-class dataset
test_infonce(
    "Three classes",
    [0, 0, 1, 1, 2, 2] * 3,
    1024
)

# 80-class dataset
test_infonce(
    "80 classes",
    list(range(80)) * 2,
    1024
)

# Multiclass without background
test_infonce(
    "Foreground negatives only",
    [0, 0, 1, 1],
    0
)

# No same-class positive pairs
test_infonce(
    "No positive pairs",
    [0, 1, 2, 3],
    1024,
    expect_positive=False
)

# Single foreground object
test_infonce(
    "Single object",
    [0],
    64,
    expect_positive=False
)

# No foreground objects
test_infonce(
    "Empty foreground",
    [],
    64,
    expect_positive=False
)

# Single class without any negatives
test_infonce(
    "No negatives",
    [0, 0, 0],
    0,
    expect_positive=False
)

print("\nAll InfoNCE tests passed!")
