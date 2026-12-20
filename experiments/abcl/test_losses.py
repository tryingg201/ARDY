import torch
from losses import ABCLLoss, BackgroundSensitivity, js_divergence

torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

a = torch.randn(8, 23, device=device, requires_grad=True)
b = torch.randn(8, 23, device=device, requires_grad=True)
labels = torch.randint(0, 23, (8,), device=device)

assert torch.allclose(
    js_divergence(a, a),
    torch.zeros(8, device=device),
    atol=1e-6
)
print("PASS: Identical predictions")

estimator = BackgroundSensitivity(23)
estimator.update(a, b, labels)
scores = estimator.compute()

assert torch.all((scores >= 0) & (scores <= 1))
assert estimator.count.sum().item() == 8
print("PASS: Background sensitivity")

for mode in ["baseline", "augmentation", "fixed", "adaptive"]:
    loss_fn = ABCLLoss(mode=mode).to(device)
    loss_fn.set_sensitivity(scores)

    result = loss_fn(a, labels, b)
    assert torch.isfinite(result["loss"])

    a.grad = None
    b.grad = None
    result["loss"].backward()

    assert torch.isfinite(a.grad).all()

    if b.grad is not None:
        assert torch.isfinite(b.grad).all()

    print("PASS:", mode, "| Loss:", result["loss"].item())

loss_fn = ABCLLoss(mode="adaptive").to(device)
valid = torch.zeros(8, dtype=torch.bool, device=device)
result = loss_fn(a, labels, b, valid_mask=valid)

assert result["valid_pairs"] == 0
assert result["consistency"].item() == 0
print("PASS: Invalid mask fallback")

scores = torch.zeros(23)
scores[0] = 0.8
scores[1] = 0.2

loss_fn.set_sensitivity(scores)
weights = loss_fn.class_weights()

assert abs(weights[0].item() - 2.6) < 1e-5
assert abs(weights[1].item() - 1.4) < 1e-5

print("PASS: Adaptive weights")

fixed = ABCLLoss(mode="fixed").to(device)
adaptive = ABCLLoss(mode="adaptive", alpha=0).to(device)
adaptive.set_sensitivity(scores)

assert torch.allclose(
    fixed(a, labels, b)["loss"],
    adaptive(a, labels, b)["loss"]
)

print("PASS: Alpha zero equals fixed")
print("ALL ABCL LOSS TESTS PASSED")
