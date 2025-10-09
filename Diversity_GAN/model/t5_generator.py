from transformers import T5ForConditionalGeneration
from transformers import AutoModelForSeq2SeqLM
import torch
import torch.nn as nn

class T5Generator(nn.Module):
    def __init__(self, model_name, device, train_param = 'encoder_only'):
        super(T5Generator, self).__init__()
        self.device = device
        self.T5 = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.T5.to(device)

        if train_param == 'encoder_only':
            print('train encoder only==========================')
            for param in self.T5.parameters():
                param.requires_grad = False
            for param in self.T5.encoder.parameters():
                param.requires_grad = True
        else:
            print('train all==========================')
            for param in self.T5.parameters():
                param.requires_grad = True


    
    def forward(self, batch_enc, batch_attn, inference=False):
        batch_enc, batch_attn = batch_enc.to(self.device), batch_attn.to(self.device) 
        outputs = self.T5.encoder(input_ids=batch_enc, attention_mask=batch_attn)  
        outputs = outputs.last_hidden_state  

        outputs_pooling = torch.mean(outputs, dim=1) 


        
        if inference:
            decode_ids = self.T5.generate(input_ids=batch_enc, attention_mask=batch_attn)  
            return outputs_pooling, decode_ids 
        else:
            return outputs_pooling
