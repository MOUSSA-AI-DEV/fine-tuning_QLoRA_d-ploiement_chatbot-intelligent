import os
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim

from src.model import SimpleModel


def train(epochs=100, lr=0.01, checkpoint_path="artifacts/checkpoints/simple_model.pth"):
    """Run a minimal PyTorch training loop: forward -> loss -> backward -> step."""
    torch.manual_seed(42)

    # Dataset pédagogique : y = x1 + x2
    X = torch.tensor(
        [
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
        ],
        dtype=torch.float32,
    )
    Y = torch.tensor(
        [
            [3],
            [5],
            [7],
            [9],
        ],
        dtype=torch.float32,
    )

    model = SimpleModel()
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    for epoch in range(epochs):
        # 1. Forward
        predictions = model(X)

        # 2. Loss
        loss = criterion(predictions, Y)

        # 3. Reset gradients
        optimizer.zero_grad()

        # 4. Backward
        loss.backward()

        # 5. Update weights
        optimizer.step()

        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:3d}/{epochs} | Loss: {loss.item():.6f}")

    parent = os.path.dirname(checkpoint_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    torch.save(model.state_dict(), checkpoint_path)

    with torch.no_grad():
        final_preds = model(X)
        print("\nFinal predictions:", final_preds.squeeze().tolist())
        print("Expected targets :", Y.squeeze().tolist())
        print("Learned weights  :", model.linear.weight.data.tolist(), "bias:", model.linear.bias.data.tolist())

    print(f"Training completed! Checkpoint saved to {checkpoint_path}")


if __name__ == "__main__":
    train()
