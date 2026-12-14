"""Load cropped packaging images into PyTorch DataLoaders."""

from pathlib import Path
from typing import List, Tuple
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Standard RGB normalization values for CNNs
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(img_size: int = 128) -> Tuple[transforms.Compose, transforms.Compose]:
    """Create image transforms for training and validation/testing."""
    # Resize, randomly flip horizontally, convert to tensor, and normalize
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    # Resize and normalize without random flips for fair evaluation
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    return train_tf, eval_tf


def create_dataloaders(
    data_dir: str = "data/extracted",
    img_size: int = 128,
    batch_size: int = 32,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Build train, validation, and test DataLoaders from extracted folders."""
    root = Path(data_dir)
    train_tf, eval_tf = get_transforms(img_size=img_size)

    # Load each split folder where subfolder names become class labels
    train_ds = datasets.ImageFolder(root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(root / "valid", transform=eval_tf)
    test_ds = datasets.ImageFolder(root / "test", transform=eval_tf)

    # Shuffle training data each epoch; keep val and test order fixed
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, train_ds.classes


if __name__ == "__main__":
    # Verify DataLoaders and tensor shapes
    train_dl, val_dl, test_dl, classes = create_dataloaders()
    print("Classes:", classes)
    print(f"Batches -> train: {len(train_dl)}, val: {len(val_dl)}, test: {len(test_dl)}")

    # Pull one sample batch to check shape
    images, labels = next(iter(train_dl))
    print("Image batch shape:", tuple(images.shape))
    print("Label batch shape:", tuple(labels.shape))
