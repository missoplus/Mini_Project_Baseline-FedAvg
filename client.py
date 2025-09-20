import os
import time
import flwr as fl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models import MLP
from data_mnist import load_mnist_per_client

def get_env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default

SERVER_ADDR = os.getenv("SERVER_ADDR", "127.0.0.1:8081")
CLIENT_ID   = get_env_int("CLIENT_ID", 0)
NUM_CLIENTS = get_env_int("NUM_CLIENTS", 3)
BATCH_SIZE  = get_env_int("BATCH_SIZE", 64)
EPOCHS_PER_ROUND = get_env_int("EPOCHS", 1)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

class FedAvgClient(fl.client.NumPyClient):
    def __init__(self, train_loader: DataLoader, test_loader: DataLoader):
        self.model = MLP().to(DEVICE)
        self.train_loader = train_loader
        self.test_loader = test_loader

    def get_parameters(self, config):
        return [p.detach().cpu().numpy() for p in self.model.state_dict().values()]

    def set_parameters(self, params):
        state_dict = self.model.state_dict()
        for (k, _), w in zip(state_dict.items(), params):
            state_dict[k] = torch.tensor(w)
        self.model.load_state_dict(state_dict, strict=False)

    def fit(self, parameters, config):
        if parameters:
            self.set_parameters(parameters)
        self.model.train()
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        for _ in range(int(config.get("epochs", EPOCHS_PER_ROUND))):
            for xb, yb in self.train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                loss = F.cross_entropy(self.model(xb), yb)
                loss.backward()
                opt.step()
        return self.get_parameters(config), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        if parameters:
            self.set_parameters(parameters)
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in self.test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = self.model(xb).argmax(1)
                correct += (pred == yb).sum().item()
                total   += yb.numel()
        acc = correct / total
        return 1.0 - acc, total, {"acc": acc}

def main():
    train_loaders, test_loader = load_mnist_per_client(NUM_CLIENTS, BATCH_SIZE)
    client = FedAvgClient(train_loaders[CLIENT_ID], test_loader)
    retries = 5
    for attempt in range(1, retries+1):
        try:
            print(f"[client {CLIENT_ID}] Connecting to {SERVER_ADDR}")
            fl.client.start_client(server_address=SERVER_ADDR, client=client.to_client())
            break
        except Exception as e:
            print(f"[client {CLIENT_ID}] failed: {e}")
            time.sleep(2)

if __name__ == "__main__":
    main()
