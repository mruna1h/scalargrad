import torch
from engine import Value


def test_reused_variable_expression():
    x_v, y_v = Value(-2.0, label="x"), Value(3.0, label="y")
    z_v = (x_v * y_v + x_v**2) / (y_v + 1.0)
    out_v = (
        z_v.tanh()
        + (x_v - y_v).ReLU()
        + (3.0 - x_v).ReLU()
        + 2.0 * x_v
        - 5.0 / (y_v + 2.0)
    ).exp()
    out_v.backward()

    x_t = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
    y_t = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    z_t = (x_t * y_t + x_t**2) / (y_t + 1.0)
    out_t = torch.exp(
        torch.tanh(z_t)
        + torch.relu(x_t - y_t)
        + torch.relu(3.0 - x_t)
        + 2.0 * x_t
        - 5.0 / (y_t + 2.0)
    )
    out_t.backward()

    tol = 1e-4  # required: at least 4 decimal places
    assert abs(out_v.data - out_t.item()) < tol
    assert abs(x_v.grad - x_t.grad.item()) < tol
    assert abs(y_v.grad - y_t.grad.item()) < tol

    print("[Test 1: Reused-Variable Expression]")
    print(f"  out : ours={out_v.data:.8f} | torch={out_t.item():.8f}")
    print(f"  dx  : ours={x_v.grad:.8f} | torch={x_t.grad.item():.8f}")
    print(f"  dy  : ours={y_v.grad:.8f} | torch={y_t.grad.item():.8f}")


def test_single_neuron_gradients():
    """Verify gradients through a 2-input tanh neuron with squared error loss."""
    x1_v, x2_v = Value(1.5), Value(-0.7)
    w1_v, w2_v, b_v = Value(-0.4), Value(0.9), Value(0.2)
    y_target = 1.0
    pred_v = (w1_v * x1_v + w2_v * x2_v + b_v).tanh()
    loss_v = (pred_v - y_target) ** 2
    loss_v.backward()

    x1_t = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    x2_t = torch.tensor(-0.7, dtype=torch.float64, requires_grad=True)
    w1_t = torch.tensor(-0.4, dtype=torch.float64, requires_grad=True)
    w2_t = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    pred_t = torch.tanh(w1_t * x1_t + w2_t * x2_t + b_t)
    loss_t = (pred_t - y_target) ** 2
    loss_t.backward()

    tol = 1e-4
    for name, v, t in [("w1", w1_v, w1_t), ("w2", w2_v, w2_t), ("b", b_v, b_t)]:
        assert abs(v.grad - t.grad.item()) < tol, f"{name} grad mismatch"

    print("[Test 2: Single Neuron Backprop]")
    print(f"  dw1 : ours={w1_v.grad:.8f} | torch={w1_t.grad.item():.8f}")
    print(f"  dw2 : ours={w2_v.grad:.8f} | torch={w2_t.grad.item():.8f}")
    print(f"  db  : ours={b_v.grad:.8f} | torch={b_t.grad.item():.8f}")


if __name__ == "__main__":
    test_reused_variable_expression()
    test_single_neuron_gradients()
    print("\nALL GRADIENT VERIFICATION TESTS PASSED (within 1e-4).")
