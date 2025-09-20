import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

def load_mnist_per_client(num_clients=3, batch_size=64):
    transform = transforms.Compose([transforms.ToTensor()])
    trainset = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    testset  = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    # تقسیم داده بین کلاینت‌ها
    shard = len(trainset) // num_clients
    train_loaders = []
    for i in range(num_clients):
        subset = Subset(trainset, list(range(i*shard, (i+1)*shard)))
        train_loaders.append(DataLoader(subset, batch_size=batch_size, shuffle=True))

    test_loader = DataLoader(testset, batch_size=batch_size)
    return train_loaders, test_loader
