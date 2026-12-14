import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os

# Define image transforms for preprocessing (resize, normalize)
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Resize all images to 128x128
    transforms.RandomHorizontalFlip(),  # Randomly flip images horizontally
    transforms.RandomRotation(10),  # Randomly rotate images by up to 10 degrees
    transforms.RandomVerticalFlip(),  # Randomly flip images vertically
    transforms.ToTensor(),          # Convert images to tensor
    transforms.Normalize([0.5], [0.5])  # Normalize pixel values
])

# Assume folder structure: ./data/train/cat & ./data/train/dog
# Each folder contains corresponding images
train_dataset = datasets.ImageFolder(root='./data/train', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Define a simple CNN for binary classification
class CatDogCNN(nn.Module):
    def __init__(self):
        super(CatDogCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)  # First convolutional layer
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)               # Downsampling
        self.fc1 = nn.Linear(32 * 32 * 32, 1)         # Fully connected layer for binary output
 
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # Conv1 -> ReLU -> Pool
        x = self.pool(F.relu(self.conv2(x)))  # Conv2 -> ReLU -> Pool
        x = x.view(-1, 32 * 32 * 32)          # Flatten before FC
        return torch.sigmoid(self.fc1(x))     # Sigmoid for binary output

model = CatDogCNN()

# Binary cross-entropy loss for binary classification
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(10):
    for images, labels in train_loader:
        labels = labels.float().unsqueeze(1)  # Convert to float and shape [B, 1]
        outputs = model(images)              # Forward pass
        loss = criterion(outputs, labels)    # Compute loss
 
        optimizer.zero_grad()                # Clear gradients
        loss.backward()                      # Backpropagation
        optimizer.step()                     # Update weights
 
    print(f'Epoch {epoch+1}, Loss: {loss.item():.4f}')

from PIL import Image

#test the model on a single image
with torch.no_grad():
    # Load a single image
    image = Image.open('./data/train/cat/00000-4122619873.png').convert('RGB') # in this stage we are testing the model on a single image with same image that we used for training but in the real world we will use different images for testing the model
    image = transform(image).unsqueeze(0)  # Add batch dimension
    # Make a prediction
    output = model(image)
    # Get the predicted class
    _, predicted = torch.max(output, 1)
    print(f'Predicted class: {predicted.item()}')