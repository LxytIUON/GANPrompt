import torch.nn as nn
import torch

class Discriminator(nn.Module):
    def __init__(self,config):
        super(Discriminator, self).__init__()
        self.config = config
        self.cate_num = len(self.config.data_set)

        self.decoder1 = torch.nn.Linear(768, 256, bias=False)
        self.decoder2 = torch.nn.Linear(256, 64, bias=False)
        self.decoder3 = torch.nn.Linear(64, 2 + config.attr_num *2, bias=False)
        self.softmax = nn.Softmax(dim=1)

        torch.nn.init.xavier_uniform_(self.decoder1.weight)
        torch.nn.init.xavier_uniform_(self.decoder2.weight)
        torch.nn.init.xavier_uniform_(self.decoder3.weight)

    def forward(self, input):
        out = self.decoder3(self.decoder2(self.decoder1(input)))

        out = self.softmax(out)
        
        return out