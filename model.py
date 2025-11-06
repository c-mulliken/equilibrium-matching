import torch
import torch.nn as nn

class ResBlock(nn.Module):
    def __init__(self, channels):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += x
        out = self.relu(out)
        return out
    
class DownResBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        shortcut = self.shortcut(x)
        out += shortcut
        out = self.relu(out)
        return out

class ConditionalResNetCIFAR(nn.Module):
    def __init__(self):
        super(ConditionalResNetCIFAR, self).__init__()
        self.initial_conv = nn.Conv2d(3, 128, kernel_size=3, padding=1)
        self.resblocks = nn.Sequential(
            DownResBlock(128, 128),
            ResBlock(128),
            DownResBlock(128, 256),
            ResBlock(256),
            DownResBlock(256, 256),
            ResBlock(256)
        )
        self.fc = nn.Linear(256, 1)
        
    def forward(self, x):
        out = self.initial_conv(x)
        out = self.resblocks(out)
        out = torch.mean(out, dim=[2, 3])  # global average pooling
        out = self.fc(out)
        return out
        
