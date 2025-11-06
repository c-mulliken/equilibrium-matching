import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import ConditionalResNetCIFAR

def train(model, dataset, **kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # training hyperparams
    lr = kwargs.get('lr', 1e-3)
    batch_size = kwargs.get('batch_size', 64)
    num_epochs = kwargs.get('num_epochs', 10)
    
    # sampling hyperparams
    buffer_size = kwargs.get('buffer_size', 1000)
    buffer_prob = kwargs.get('buffer_prob', 0.95)
    step_size = kwargs.get('step_size', 0.1)
    num_steps = kwargs.get('num_steps', 100)
    alpha = kwargs.get('alpha', 0.0)
    sigma = kwargs.get('sigma', 0.1)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    buffer = torch.randn(buffer_size, 3, 32, 32).to(device)

    model.train()
    for epoch in range(num_epochs):
        for batch_idx, (data, _) in enumerate(dataloader):
            data = data.to(device)
            optimizer.zero_grad()

            num_buffer_samples = int(buffer_size * buffer_prob)
            buffer_samples = buffer[torch.randperm(buffer_size)[:num_buffer_samples]]
            x_i = torch.randn_like(data).to(device)
            x_i[:num_buffer_samples] = buffer_samples

            for k in range(num_steps):
                x_i.requires_grad_(True)
                outputs = model(x_i)
                grad_x = torch.autograd.grad(outputs.sum(), x_i)[0]
                noise = torch.randn_like(x_i).to(device) * sigma
                x_i = x_i - step_size * grad_x + noise

            loss = alpha * (model(x_i).mean()**2 + model(data).mean()**2) + model(data).mean() - model(x_i).mean()
            loss.backward()
            optimizer.step()
            buffer[torch.randperm(buffer_size)[:num_buffer_samples]] = x_i[:num_buffer_samples].detach()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), 'models/conditional_resnet_cifar.pth')

if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    cifar10_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    
    model = ConditionalResNetCIFAR()
    
    train(model, cifar10_dataset, lr=1e-3, batch_size=64, num_epochs=20)
