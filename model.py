import torch
import torch.nn as nn
from torch.utils.data import Dataset


class Classifier(nn.Module):
    def __init__(self, model):
        super().__init__()

        self.model = model
    
    def forward(self, X):
        return self.model(X)
    
    def predict(self, X):
        outs = self.forward(X)
        return torch.argmax(outs, dim=1)
    


class CustomDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    
    def __len__(self):
        return self.X.shape[0]
    
    def __getitem__(self, index):
        features = torch.tensor(self.X[index], dtype=torch.float32)
        label = torch.tensor(self.y[index], dtype=torch.long)

        return features, label
    
