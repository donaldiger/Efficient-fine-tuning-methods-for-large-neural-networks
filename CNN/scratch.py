"""
Baseline: a small 3-layer CNN trained FROM SCRATCH on CIFAR-10 at 32x32 (no pretraining, different and much smaller
architecture than ResNet18). Gives the "from scratch" reference (80.99 % CIFAR-10 test for the saved weights).

Only the train/val split is seeded (seed 27), not the weight init or the batch order, so re-running gives a slightly
different accuracy; the saved weights are the ones quoted everywhere.
SGD lr 0.01, momentum 0.9, weight decay 5e-4, batch 50, up to 20 epochs, early stopping on val loss (patience 3).

Run from the repo root: python CNN/scratch.py      Saves CNN/results/from_scratch_cnn.pth
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

from config import DATA, FROM_SCRATCH_CKPT, SPLIT_SEED

device = "mps"
num_epochs = 20
batch_size = 50
mu = 0.01
patience = 3


class ConvNet(nn.Module):
    """3 conv layers (32, 64, 128 channels, each + ReLU + 2x2 max-pool) and 3 linear layers (256, 64, 10)."""

    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def evaluate(model, loader, criterion):
    """Return (average loss, accuracy in [0, 1]) of the model on a DataLoader."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


if __name__ == "__main__":
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                          transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    train_full = torchvision.datasets.CIFAR10(root=DATA, train=True, download=False, transform=train_transform)
    val_full = torchvision.datasets.CIFAR10(root=DATA, train=True, download=False, transform=transform)
    perm = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(SPLIT_SEED))
    train_data = torch.utils.data.Subset(train_full, perm[:45000].tolist())
    val_data = torch.utils.data.Subset(val_full, perm[45000:].tolist())
    test_data = torchvision.datasets.CIFAR10(root=DATA, train=False, download=False, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)

    model = ConvNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=mu, momentum=0.9, weight_decay=5e-4)

    best_val_loss, best_weights, epochs_no_improve = float("inf"), None, 0
    for epoch in range(num_epochs):
        model.train()
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            loss = criterion(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (i + 1) % 200 == 0:
                print(f"Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        print(f"Epoch [{epoch + 1}/{num_epochs}] val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss, epochs_no_improve = val_loss, 0
            best_weights = copy.deepcopy(model.state_dict())
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_weights)                       # restore best epoch
    torch.save(model.state_dict(), FROM_SCRATCH_CKPT)

    _, test_acc = evaluate(model, test_loader, criterion)
    print(f"Accuracy of the network: {100 * test_acc:.2f} %")
