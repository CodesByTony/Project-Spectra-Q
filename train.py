# train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import models, transforms
from dataset import QualityInspectionDataset
import os

# --- 1. Configuration ---
# All the key parameters for our training process.

# Data and model paths
DATA_DIR = 'data'
MODEL_SAVE_PATH = 'spectra_q_model.pth' # The name for our saved model file

# Training hyperparameters
LEARNING_RATE = 0.001
BATCH_SIZE = 32
NUM_EPOCHS = 10  # An epoch is one full pass through the entire dataset

# Model architecture
# We are using a pre-trained ResNet18 model
# 'pretrained=True' means we load weights trained on ImageNet
MODEL_NAME = 'resnet18'

# --- 2. Data Preparation ---
# Define the transformations for our images.
# We add normalization which is standard for pre-trained models.
# The mean and std values are specific to ImageNet models.
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(), # Randomly flip images horizontally
    transforms.RandomRotation(10),     # Randomly rotate images by up to 10 degrees
    transforms.ColorJitter(brightness=0.2, contrast=0.2), # Randomly change 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create the full dataset
full_dataset = QualityInspectionDataset(data_dir=DATA_DIR, transform=data_transform)

# Split the dataset into training and validation sets
# 80% for training, 20% for validation
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# Create DataLoaders for training and validation
# DataLoaders handle batching, shuffling, and loading data efficiently
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Data loaded. Training set size: {len(train_dataset)}, Validation set size: {len(val_dataset)}")


# --- 3. Model Setup ---
# Load the pre-trained ResNet18 model
model = models.resnet18(pretrained=True)

# Freeze all the layers in the network
# We don't want to change the pre-trained features initially
for param in model.parameters():
    param.requires_grad = False

# Replace the final layer (the "classifier")
# The original ResNet18 has 1000 outputs, we only need 2 (perfect/defective)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2) # 2 output classes

# Check for a GPU, otherwise use CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device) # Move the model to the correct device

print(f"Model '{MODEL_NAME}' loaded and moved to device: {device}")


# --- 4. Training Setup ---
# Define the loss function and optimizer
criterion = nn.CrossEntropyLoss() # Good for classification problems
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE) # Only optimizes the new final layer


# --- 5. The Training Loop ---
print("Starting training...")
for epoch in range(NUM_EPOCHS):
    
    # --- Training Phase ---
    model.train() # Set the model to training mode
    running_loss = 0.0
    
    for inputs, labels in train_loader:
        # Move inputs and labels to the same device as the model
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Zero the parameter gradients (clears old results)
        optimizer.zero_grad()
        
        # Forward pass: get model predictions
        outputs = model(inputs)
        
        # Calculate the loss
        loss = criterion(outputs, labels)
        
        # Backward pass: calculate gradients
        loss.backward()
        
        # Update the model's weights
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
    
    epoch_loss = running_loss / len(train_dataset)

    # --- Validation Phase ---
    model.eval() # Set the model to evaluation mode
    val_loss = 0.0
    corrects = 0
    
    # We don't need to calculate gradients during validation
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item() * inputs.size(0)
            
            # Get the predictions (the class with the highest score)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == labels.data)

    val_epoch_loss = val_loss / len(val_dataset)
    val_epoch_acc = corrects.double() / len(val_dataset)

    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.4f}")

print("Training finished.")


# --- 6. Save the Trained Model ---
# We save the model's 'state_dict', which is a dictionary of all its learned weights
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"Model saved to {MODEL_SAVE_PATH}")