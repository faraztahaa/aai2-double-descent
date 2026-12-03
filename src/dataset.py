import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


def get_mnist_dataloaders(
    n_train: int = 4000,
    noise_rate: float = 0.15,
    batch_size: int = 128,
    seed: int = 42,
):
    """
    Loads MNIST, subsamples n_train training examples, and corrupts a fraction
    (noise_rate) of training labels to random incorrect classes.
    Test labels remain 100% clean.
    """
    generator = torch.Generator().manual_seed(seed)

    # Standard MNIST normalization (mean=0.1307, std=0.3081)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    full_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    # 1. Deterministically pick n_train random indices from the 60,000 training images
    perm = torch.randperm(len(full_train), generator=generator)
    selected_indices = perm[:n_train]

    # 2. Inject controlled label noise into the selected training labels
    num_noisy = int(n_train * noise_rate)
    noisy_positions = torch.randperm(n_train, generator=generator)[:num_noisy]

    for pos in noisy_positions:
        orig_idx = selected_indices[pos].item()
        original_label = full_train.targets[orig_idx].item()

        # Pick a random digit in [0, 9] that is guaranteed NOT to be the original label
        offset = torch.randint(1, 10, (1,), generator=generator).item()
        new_label = (original_label + offset) % 10
        full_train.targets[orig_idx] = new_label

    train_subset = Subset(full_train, selected_indices)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

    return train_loader, test_loader