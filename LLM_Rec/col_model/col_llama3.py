from transformers import LlamaForCausalLM, AutoTokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from .din import DeepInterestNetwork
from .hgn import hgn
from .modules.mlp import MLP
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
    PeftConfig)
class CoLLama2Rec(nn.Module):
    def __init__(self, config):
        super(CoLLama2Rec, self).__init__()
        self.config = config
        self.device = config.device

        self.llama = LlamaForCausalLM.from_pretrained(config.base_model, load_in_8bit=config.load_in_8bit, torch_dtype=torch.float16, device_map={'': config.device})
        self.llama = prepare_model_for_kbit_training(self.llama)
        self.lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj",], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        self.llama = get_peft_model(self.llama, self.lora_config)
        
        self.llama = PeftModel.from_pretrained(self.llama,config.lora_checkpoint,is_trainable=False,use_safetensors=True)

        # tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        self.tokenizer.pad_token_id = 0 
        self.tokenizer.padding_side = "left" 

        self.tokenizer.add_tokens(["<UserID>", "<TargetItemID>","<ConcatEmb>"])

        self.llama.resize_token_embeddings(len(self.tokenizer))
        self.llama.get_input_embeddings()

        self.user_token = self.tokenizer.encode("<UserID>", add_special_tokens=False)
        self.tar_token = self.tokenizer.encode("<TargetItemID>", add_special_tokens=False)
        self.concat_token = self.tokenizer.encode("<ConcatEmb>", add_special_tokens=False)

        if config.sm == 'din':
            self.sm_model = DeepInterestNetwork(config).to(self.device)
        elif config.sm == 'hgn':
            self.sm_model = hgn(config).to(self.device)

        self.sm_checkpoint = torch.load(self.config.sm_checkpoint, map_location=torch.device(self.device))

        try:
            self.sm_model.load_state_dict(self.sm_checkpoint)
        except RuntimeError:
            self.sm_model.load_state_dict(self.sm_checkpoint['sm_model']) 

        self.mlp_tar = MLP(input_dim=self.config.embedding_size, output_dim=4096)
        self.mlp_user = MLP(input_dim=self.config.embedding_size, output_dim=4096)
        self.mlp_concat = MLP(input_dim=1, output_dim=4096)

    def save_mlp_parameters(self, filepath):
        '''
        model.save_mlp_parameters('path_to_save_your_model.pth')
        '''
        torch.save({
            'mlp_tar': self.mlp_tar.state_dict(),
            'mlp_user': self.mlp_user.state_dict(),
            'mlp_concat':self.mlp_concat.state_dict(),
        }, filepath)

    def save_sm_parameters(self, filepath):
        torch.save(self.sm_model.state_dict(), filepath)

    def save_lora_parameters(self, filepath):
        state_dict = self.llama.state_dict()
    
        lora_state_dict = {k: v for k, v in state_dict.items() if "lora_" in k}
    
        torch.save(lora_state_dict, filepath)

    def set_peft_model_state_dict(self, model, peft_model_state_dict, adapter_name="default"):
        state_dict = peft_model_state_dict

        peft_model_state_dict = {}
        parameter_prefix = "lora_"

        for k, v in state_dict.items():
            if parameter_prefix in k:
                suffix = k.split(parameter_prefix)[1]
                if "." in suffix:
                    suffix_to_replace = ".".join(suffix.split(".")[1:])
                    k = k.replace(suffix_to_replace, f"{adapter_name}.{suffix_to_replace}")
                else:
                    k = f"{k}.{adapter_name}"
                peft_model_state_dict[k] = v
            else:
                peft_model_state_dict[k] = v

        model.load_state_dict(peft_model_state_dict, strict=False)

        return model

    def preprocess_logits_for_metrics_llama3(self, logits, input_ids):
        labels = input_ids.clone()
        labels_index = torch.argwhere(torch.bitwise_or(labels == 9642, labels == 2822))

        gold = torch.where(labels[labels_index[:, 0], labels_index[:, 1]] == 2822, 0, 1)
        labels_index[: , 1] = labels_index[: , 1] - 1
        logits = logits.softmax(dim=-1)
        
        logits= logits[labels_index[:, 0], labels_index[:, 1]][:,[2822, 9642]]

        return logits[:, 1][2::3], gold[2::3]

    def forward(self, input_ids, user, his_id, tar_id):
        target_embedding, user_embedding, output_emb = self.sm_model(his_id, tar_id, user)

        inputs_embeds = self.llama.get_input_embeddings()(input_ids)

        target_embedding = self.mlp_tar(target_embedding)
        user_embedding = self.mlp_user(user_embedding)
        output_emb = self.mlp_concat(output_emb)

        if self.config.load_in_8bit:
            inputs_embeds[input_ids == self.user_token[0]] = user_embedding.to(inputs_embeds.dtype)
            inputs_embeds[input_ids == self.tar_token[0]] = target_embedding.to(inputs_embeds.dtype)
            inputs_embeds[input_ids == self.concat_token[0]] = output_emb.to(inputs_embeds.dtype)
            
        else:
            inputs_embeds = inputs_embeds.float()
            inputs_embeds[input_ids == self.user_token[0]] = user_embedding.float()
            inputs_embeds[input_ids == self.tar_token[0]] = target_embedding.float()
            inputs_embeds[input_ids == self.concat_token[0]] = output_emb.float()
        outputs = self.llama(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            use_cache=False, 
        )
        pre, label = self.preprocess_logits_for_metrics_llama3(outputs.logits, input_ids)

        if not self.config.load_in_8bit:
            pre = pre

        return pre



