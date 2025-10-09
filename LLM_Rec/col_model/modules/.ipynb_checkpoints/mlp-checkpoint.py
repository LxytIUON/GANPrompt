import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim=768, output_dim=4096):
        super(MLP, self).__init__()
        # 第一层全连接层，将输入维度映射到第一个隐藏层
        self.fc1 = nn.Linear(input_dim, 256)
        # 第二层全连接层，将第一个隐藏层的输出映射到第二个隐藏层
        self.fc2 = nn.Linear(256, 1024)
        # 第三层全连接层，将第二个隐藏层的输出映射到输出层
        self.fc3 = nn.Linear(1024, output_dim)
        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        # 应用ReLU激活函数
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)  # 最后一层通常不加激活函数，除非你有特定需求
        return x