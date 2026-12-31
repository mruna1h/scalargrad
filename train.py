import math
import random
import matplotlib.pyplot as plt
from nn import MLP

def make_moons(n_samples=200, noise=0.14, seed=42):

    rng = random.Random(seed)
    half = n_samples // 2
    rows = []

    for i in range(half):
        theta = math.pi * i / max(1, half - 1)
        x1 = math.cos(theta) + rng.gauss(0.0, noise)
        x2 = math.sin(theta) + rng.gauss(0.0, noise)
        rows.append(([x1, x2], 1.0))

    for i in range(n_samples - half):
        theta = math.pi * i / max(1, n_samples - half - 1)
        x1 = 1.0 - math.cos(theta) + rng.gauss(0.0, noise)
        x2 = 0.5 - math.sin(theta) + rng.gauss(0.0, noise)
        rows.append(([x1, x2], -1.0))

    rng.shuffle(rows)
    return [r[0] for r in rows], [r[1] for r in rows]

def standardize_split(X_train, X_test):
    n_features = len(X_train[0])
    means, stds = [], []

    for j in range(n_features):
        col = [row[j] for row in X_train]
        m = sum(col) / len(col)
        var = sum((v - m) ** 2 for v in col) / len(col)
        means.append(m)
        stds.append(math.sqrt(var) if var > 0.0 else 1.0)

    def transform(rows):
        return [[(row[j] - means[j]) / stds[j] for j in range(n_features)] for row in rows]

    return transform(X_train), transform(X_test)

def predict_score(model, x):
    out = x
    for layer in model.layers:
        next_out = []

        for n in layer.neurons:
            s = n.b.data + sum(wi.data*xi for wi, xi in zip(n.w, out))

            if n.activation == "ReLU":
                s = s if s > 0.0 else 0.0
            elif n.activation == "tanh":
                s = math.tanh(s)

            next_out.append(s)
        out = next_out
    return out[0]

def evaluate(model, X, y):
    losses = []
    correct = 0

    for xi, yi in zip(X, y):
        score = predict_score(model, xi)
        losses.append(max(0.0, 1.0 - yi*score))
        pred = 1.0 if score > 0.0 else -1.0

        if pred == yi:
            correct += 1

    return sum(losses) / len(losses), correct / len(y)

def plot_loss_curve(train_losses, test_losses, filename="loss_curve.png"):
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, train_losses, label="Train Loss", linewidth=2)
    plt.plot(epochs, test_losses, label="Test Loss", linewidth=2, linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Max-Margin Hinge Loss")
    plt.title("Training & Test Loss vs. Epochs")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()

def plot_decision_boundary(model, X_train, y_train, X_test, y_test, filename="decision_boundary.png"):
    all_x1 = [p[0] for p in X_train] + [p[0] for p in X_test]
    all_x2 = [p[1] for p in X_train] + [p[1] for p in X_test]

    x1_min, x1_max = min(all_x1) - 0.5, max(all_x1) + 0.5
    x2_min, x2_max = min(all_x2) - 0.5, max(all_x2) + 0.5

    steps = 70
    xs = [x1_min + (x1_max - x1_min) * i / (steps - 1) for i in range(steps)]
    ys = [x2_min + (x2_max - x2_min) * j / (steps - 1) for j in range(steps)]
    Z = [[predict_score(model, [x, y]) for x in xs] for y in ys]

    plt.figure(figsize=(7, 5.5))
    plt.contourf(xs, ys, Z, levels=[-1e9, 0.0, 1e9], colors=["#ffb3ba", "#bae1ff"], alpha=0.55)
    plt.contour(xs, ys, Z, levels=[0.0], colors=["#222222"], linewidths=1.5)

    # Plot training points (faint) and held-out test points (highlighted)
    tr_pos = [p for p, lbl in zip(X_train, y_train) if lbl > 0]
    tr_neg = [p for p, lbl in zip(X_train, y_train) if lbl < 0]
    te_pos = [p for p, lbl in zip(X_test, y_test) if lbl > 0]
    te_neg = [p for p, lbl in zip(X_test, y_test) if lbl < 0]

    plt.scatter([p[0] for p in tr_pos], [p[1] for p in tr_pos], c="#1f77b4", alpha=0.4, s=28, label="Train (+1)")
    plt.scatter([p[0] for p in tr_neg], [p[1] for p in tr_neg], c="#d62728", alpha=0.4, s=28, label="Train (-1)")
    plt.scatter([p[0] for p in te_pos], [p[1] for p in te_pos], c="#1f77b4", edgecolors="black", s=60, marker="s", label="Test (+1)")
    plt.scatter([p[0] for p in te_neg], [p[1] for p in te_neg], c="#d62728", edgecolors="black", s=60, marker="s", label="Test (-1)")

    plt.xlabel("Feature 1 (standardized)")
    plt.ylabel("Feature 2 (standardized)")
    plt.title("2D Decision Boundary (Pure-Python Scalar Autograd MLP)")
    plt.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()

def main():

    # Train-Test split
    X, y = make_moons(n_samples=200, noise=0.14, seed=42)
    split = int(0.8 * len(X))
    X_train, X_test = standardize_split(X[:split], X[split:])
    y_train, y_test = y[:split], y[split:]

    model = MLP(n_in=2, layer_sizes=[8, 8, 1], hidden_activation="ReLU", seed=42)
    print(f"Model: {model}")

    params = model.parameters()
    velocities = [0.0] * len(params)
    rng = random.Random(42)

    epochs = 30
    batch_size = 32
    beta = 0.85
    weight_decay = 1e-4

    train_losses, test_losses = [], []

    for epoch in range(1, epochs + 1):
        indices = list(range(len(X_train)))
        rng.shuffle(indices)
        rng.shuffle(indices)
        lr = 0.12 * (1.0 - 0.8 * (epoch - 1) / epochs)

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            scores = [model(X_train[i]) for i in batch_idx]

            # Max-margin hinge loss: mean(max(0, 1 - yi*scorei))
            loss = sum(
                (1.0 + (-y_train[i]) * score).ReLU() 
                for i, score in zip(batch_idx, scores)
                ) * (1.0 / len(batch_idx))

            model.zero_grad()
            loss.backward()

            for k, p in enumerate(params):
                grad = p.grad + 2.0 * weight_decay * p.data
                velocities[k] = beta * velocities[k] + grad
                p.data -= lr * velocities[k]

        tr_loss, tr_acc = evaluate(model, X_train, y_train)
        te_loss, te_acc = evaluate(model, X_test, y_test)
        train_losses.append(tr_loss)
        test_losses.append(te_loss)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:2d}/{epochs} | "
                f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.2%} | "
                f"Test Acc: {te_acc:.2%}"
            )

    _, final_test_acc = evaluate(model, X_test, y_test)
    print(f"\nFinal Test Accuracy: {final_test_acc:.2%}")

    plot_loss_curve(train_losses, test_losses)
    plot_decision_boundary(model, X_train, y_train, X_test, y_test)

if __name__ == "__main__":
    main()

