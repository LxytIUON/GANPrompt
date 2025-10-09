import torch
import torch.nn as nn
from .modules.fullyconnected_layer import FullyConnectedLayer
from .modules.attention_pooling_layer import AttentionSequencePoolingLayer

class DeepInterestNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.name = 'din'

        self.device = config.device

        self.embedding_size = config.embedding_size

        self.regularization_weight = []

        # user and item embeddings
        item_embedding_matrix = torch.load(
            '/root/autodl-fs/data/'  + config.data + '/item.pt').to(self.device)
        user_embedding_matrix = torch.load(
            '/root/autodl-fs/data/'  + config.data + '/user.pt').to(self.device)
        print('load original embedding========')

        # Create a zero row and concatenate it to the beginning of item_embedding_matrix
        zero_row = torch.zeros((1, item_embedding_matrix.shape[1])).to(self.device)
        item_embedding_matrix = torch.cat((zero_row, item_embedding_matrix), dim=0)
        zero_row = torch.zeros((1, user_embedding_matrix.shape[1])).to(self.device)
        user_embedding_matrix = torch.cat((zero_row, user_embedding_matrix), dim=0)

        self.item_embedding_layer = nn.Embedding.from_pretrained(item_embedding_matrix, freeze=True)
        self.user_embedding_layer = nn.Embedding.from_pretrained(user_embedding_matrix, freeze=True)

        self.attn = AttentionSequencePoolingLayer(embedding_dim=self.embedding_size)

        self.fc_layer = FullyConnectedLayer(input_size=2 * self.embedding_size,
                                            hidden_unit=[200, 80, 1],
                                            bias=[True, True, False],
                                            batch_norm=False,
                                            sigmoid=True,
                                            activation='dice',
                                            dice_dim=3)

    def add_regularization_weight(self, weight_list, l1=0.1, l2=0.1):
        # 对于参数，将其放在一个列表中以保持与get_regularization_loss()兼容
        if isinstance(weight_list, torch.nn.parameter.Parameter):
            weight_list = [weight_list]
        # For generators, filters and ParameterLists, convert them to a list of tensors to avoid bugs.
        else:
            weight_list = list(weight_list)
        self.regularization_weight.append((weight_list, l1, l2))

    def get_regularization_loss(self, ):
        '''
            计算正则化损失(l1 or l2)
        '''
        total_reg_loss = torch.zeros((1,), device=self.device)
        for weight_list, l1, l2 in self.regularization_weight:
            for w in weight_list:
                if isinstance(w, tuple):
                    parameter = w[1]  # named_parameters
                else:
                    parameter = w
                if l1 > 0:
                    total_reg_loss += torch.sum(l1 * torch.abs(parameter))
                if l2 > 0:
                    try:
                        total_reg_loss += torch.sum(l2 * torch.square(parameter))
                    except AttributeError:
                        total_reg_loss += torch.sum(l2 * parameter * parameter)

        return total_reg_loss

    # import torchsnooper
    # @torchsnooper.snoop()
    def forward(self, user_behavior, target_item, user):

        user_behavior, target_item, user = user_behavior.to(self.device), target_item.to(self.device), user.to(self.device)
        user_behavior_embedding = self.item_embedding_layer(user_behavior)
        user_embedding = self.user_embedding_layer(user)
        browse_mask = torch.where(user_behavior == 0, 1, 0).bool()

        if self.config.embedding_size != 768:
            target_item_embedding = self.embedder(self.item_embedding_layer(target_item))
        else:
            target_item_embedding = self.item_embedding_layer(target_item)
        target_item_embedding = target_item_embedding.unsqueeze(1)

        # attn
        target_item_embedding = target_item_embedding.reshape(target_item.shape[0], 1, self.embedding_size)
        browse_atten = self.attn(target_item_embedding, user_behavior_embedding, browse_mask)
        # concat
        concat_feature = torch.cat([target_item_embedding, browse_atten], dim=-1)
        # concat_feature = concat_feature.reshape(concat_feature.shape[0], self.embedding_size*2)

        # fully-connected layers
        output = self.fc_layer(concat_feature)
        output = output.reshape(output.shape[0], 1)
        
        target_item_embedding = target_item_embedding.reshape(target_item_embedding.shape[0], self.embedding_size)
        browse_atten = browse_atten.reshape(browse_atten.shape[0], self.embedding_size)
        return target_item_embedding, browse_atten, output
