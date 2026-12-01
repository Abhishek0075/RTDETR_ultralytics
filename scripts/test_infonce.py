
import torch
from ultralytics.models.utils.loss import InfoNCELoss


criterion = InfoNCELoss(
    temperature=0.07
)

features = torch.randn(
    8, 256,
    requires_grad=True
)

labels = torch.tensor([
    0, 0,
    1, 1,
    2, 2,
    3, 3
])

loss = criterion(features, labels)

print("InfoNCE loss:", loss.item())

loss.backward()

print("Gradient shape:", features.grad.shape)

print(
    "Gradient norm:",
    features.grad.norm().item()
)

assert torch.isfinite(loss)
assert features.grad is not None
assert torch.isfinite(features.grad).all()
assert features.grad.norm() > 0

print("InfoNCE test passed!")
