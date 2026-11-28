import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

###############################
# 1. Define Permuted MNIST Dataset
###############################
class PermutedMNIST(Dataset):
    def __init__(self, mnist_dataset, permutation):
        self.mnist = mnist_dataset
        self.permutation = permutation

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, index):
        img, target = self.mnist[index]
        img = img.view(-1)  # Flatten
        img = img[self.permutation]  # Permute
        return img, target

###############################
# 2. Define Neural Network
###############################
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(784, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.fc3 = nn.Linear(1024, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

###############################
# 3. Define EWC
###############################
class EWC(object):
    def __init__(self, model, dataset, device='cuda'):
        self.model = model
        self.device = device
        self.model.eval()

        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        self._fisher = self._compute_fisher(dataset)
        self._means = {n: p.clone().detach() for n, p in self.params.items()}

    def _compute_fisher(self, dataset):
        fisher = {n: torch.zeros_like(p, device=self.device) for n, p in self.params.items()}
        data_loader = DataLoader(dataset, batch_size=32, shuffle=True)
        self.model.train()

        num_batches = 0
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.model.zero_grad()
            output = self.model(inputs)
            loss = F.cross_entropy(output, targets)
            loss.backward()

            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.data.clone().pow(2)
            num_batches += 1
            if num_batches >= 100:  # Limit for speed
                break

        for n in fisher:
            fisher[n] /= num_batches
        return fisher

    def penalty(self, model):
        loss = 0
        for n, p in model.named_parameters():
            if n in self._means:
                loss += (self._fisher[n] * (p - self._means[n]).pow(2)).sum()
        return loss

class MultiEWC:
    def __init__(self, ewc_list):
        self.ewc_list = ewc_list

    def penalty(self, model):
        total_loss = 0
        for ewc in self.ewc_list:
            total_loss += ewc.penalty(model)
        return total_loss

###############################
# 4. Training and Testing
###############################
def train(model, device, train_loader, optimizer, ewc=None, lambda_ewc=200, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = F.cross_entropy(outputs, labels)
            if ewc is not None:
                loss += lambda_ewc * ewc.penalty(model)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * inputs.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        print(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}")

def test(model, device, test_loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            pred = outputs.argmax(dim=1)
            correct += pred.eq(labels).sum().item()
    accuracy = correct / len(test_loader.dataset)
    return accuracy

###############################
# 5. Main Experiment
###############################
def main():
    # Load MNIST
    transform = transforms.ToTensor()
    mnist_train = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    mnist_test = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    # Create three random permutations
    permutation1 = np.random.permutation(784)
    permutation2 = np.random.permutation(784)
    permutation3 = np.random.permutation(784)

    # Permuted datasets
    train_task1 = PermutedMNIST(mnist_train, permutation1)
    test_task1 = PermutedMNIST(mnist_test, permutation1)
    train_task2 = PermutedMNIST(mnist_train, permutation2)
    test_task2 = PermutedMNIST(mnist_test, permutation2)
    train_task3 = PermutedMNIST(mnist_train, permutation3)
    test_task3 = PermutedMNIST(mnist_test, permutation3)

    # DataLoaders
    train_loader1 = DataLoader(train_task1, batch_size=64, shuffle=True)
    test_loader1 = DataLoader(test_task1, batch_size=64, shuffle=False)
    train_loader2 = DataLoader(train_task2, batch_size=64, shuffle=True)
    test_loader2 = DataLoader(test_task2, batch_size=64, shuffle=False)
    train_loader3 = DataLoader(train_task3, batch_size=64, shuffle=True)
    test_loader3 = DataLoader(test_task3, batch_size=64, shuffle=False)

    # 1. Create TWO models
    model_ewc = SimpleNN().to(device)
    model_plain = SimpleNN().to(device)

    # 2. Create TWO optimizers
    optimizer_ewc = optim.SGD(model_ewc.parameters(), lr=0.001)
    optimizer_plain = optim.SGD(model_plain.parameters(), lr=0.001)

    # 3. Train both models on Task 1
    print("Training Task 1 (Plain SGD)")
    train(model_plain, device, train_loader1, optimizer_plain, epochs=5)

    print("Training Task 1 (EWC)")
    train(model_ewc, device, train_loader1, optimizer_ewc, epochs=5)
    ewc_task1 = EWC(model_ewc, train_task1, device=device)

    # 4. Train both models on Task 2
    print("Training Task 2 (Plain SGD)")
    optimizer_plain = optim.SGD(model_plain.parameters(), lr=0.001)
    train(model_plain, device, train_loader2, optimizer_plain, epochs=5)

    print("Training Task 2 (EWC)")
    optimizer_ewc = optim.SGD(model_ewc.parameters(), lr=0.001)
    train(model_ewc, device, train_loader2, optimizer_ewc, ewc=ewc_task1, lambda_ewc=400, epochs=5)
    ewc_task2 = EWC(model_ewc, train_task2, device=device)

    multi_ewc = MultiEWC([ewc_task1, ewc_task2])

    # 5. Train both models on Task 3
    print("Training Task 3 (Plain SGD)")
    optimizer_plain = optim.SGD(model_plain.parameters(), lr=0.001)
    train(model_plain, device, train_loader3, optimizer_plain, epochs=5)

    print("Training Task 3 (EWC)")
    optimizer_ewc = optim.SGD(model_ewc.parameters(), lr=0.001)
    train(model_ewc, device, train_loader3, optimizer_ewc, ewc=multi_ewc, lambda_ewc=400, epochs=5)

    # 6. After all training: TEST both models
    print("\n=== Final Test Accuracies ===")

    print("Plain SGD:")
    acc1_plain = test(model_plain, device, test_loader1)
    acc2_plain = test(model_plain, device, test_loader2)
    acc3_plain = test(model_plain, device, test_loader3)

    print(f"Task 1 Accuracy: {acc1_plain * 100:.2f}%")
    print(f"Task 2 Accuracy: {acc2_plain * 100:.2f}%")
    print(f"Task 3 Accuracy: {acc3_plain * 100:.2f}%\n")

    print("EWC:")
    acc1_ewc = test(model_ewc, device, test_loader1)
    acc2_ewc = test(model_ewc, device, test_loader2)
    acc3_ewc = test(model_ewc, device, test_loader3)

    print(f"Task 1 Accuracy: {acc1_ewc * 100:.2f}%")
    print(f"Task 2 Accuracy: {acc2_ewc * 100:.2f}%")
    print(f"Task 3 Accuracy: {acc3_ewc * 100:.2f}%")


if __name__ == '__main__':
    main()
