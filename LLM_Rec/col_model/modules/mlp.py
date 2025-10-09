import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim=768, output_dim=4096):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 1024)
        self.fc3 = nn.Linear(1024, output_dim)
        self.relu = nn.ELU(alpha=1.0)
        self.dropout = nn.Dropout(p=0.5)  
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x
