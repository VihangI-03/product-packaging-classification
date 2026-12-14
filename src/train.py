"""Train and compare TwoBlockCNN vs ThreeBlockCNN on packaging crops."""

from pathlib import Path
import torch
import torch.nn as nn
from src.dataset import create_dataloaders
from src.models import ThreeBlockCNN, TwoBlockCNN


def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    """Compute classification accuracy (0.0 to 1.0) on a DataLoader."""
    model.eval()  # Switch to evaluation mode (no gradient updates)
    correct, total = 0, 0

    with torch.no_grad():  # Disable gradient tracking to save memory and speed up eval
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)  # Pick class with highest score
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / max(1, total)


def train_model(name: str, model: nn.Module, train_dl, val_dl, test_dl, device: torch.device, epochs: int = 8, lr: float = 1e-3):
    """Train one CNN model, save best validation checkpoint, and return test accuracy."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()  # Standard loss for multi-class classification
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    save_path = Path("outputs") / f"{name}.pt"

    print(f"
=== Training {name} on {device} ===")
    for epoch in range(1, epochs + 1):
        model.train()  # Switch to training mode
        running_loss = 0.0

        for images, labels in train_dl:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()  # Clear old gradients
            outputs = model(images)  # Forward pass
            loss = criterion(outputs, labels)  # Compute loss
            loss.backward()  # Backpropagate gradients
            optimizer.step()  # Update weights

            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(train_dl))
        val_acc = evaluate(model, val_dl, device)
        print(f"Epoch {epoch:02d}/{epochs:02d} | loss: {avg_loss:.4f} | val_acc: {val_acc:.3f}")

        # Save weights whenever validation accuracy improves
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)

    # Load best validation weights before testing on unseen test images
    model.load_state_dict(torch.load(save_path, map_location=device))
    test_acc = evaluate(model, test_dl, device)
    print(f"[{name}] Best val_acc: {best_val_acc:.3f} | Test acc: {test_acc:.3f}")
    return best_val_acc, test_acc


def main():
    """Run fair side-by-side training for TwoBlockCNN and ThreeBlockCNN."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl, test_dl, classes = create_dataloaders(img_size=128, batch_size=32, num_workers=2)
    print("Classes:", classes)

    results = {}
    for name, net in [("TwoBlockCNN", TwoBlockCNN(3)), ("ThreeBlockCNN", ThreeBlockCNN(3))]:
        val_acc, test_acc = train_model(name, net, train_dl, val_dl, test_dl, device, epochs=8, lr=1e-3)
        results[name] = {"best_val_acc": round(val_acc, 4), "test_acc": round(test_acc, 4)}

    print("
=== Comparison Summary ===")
    for model_name, metrics in results.items():
        print(f"  {model_name}: {metrics}")


if __name__ == "__main__":
    main()
