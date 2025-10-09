from transformers import LlamaForCausalLM, LlamaTokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from .din import DeepInterestNetwork
from .modules.mlp import MLP
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training)
class CoLLama2Rec(nn.Module):
    def __init__(self, config):
        super(CoLLama2Rec, self).__init__()
        self.config = config
        self.device = config.device

        self.llama = LlamaForCausalLM.from_pretrained(config.base_model, load_in_8bit=config.load_in_8bit, torch_dtype=torch.float16, device_map='auto',)
        if config.load_in_8bit:
            self.llama = prepare_model_for_kbit_training(self.llama)

        self.lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj",], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        self.llama = get_peft_model(self.llama, self.lora_config)
        self.llama.print_trainable_parameters()

        self.adapters_weights = torch.load(config.lora_checkpoint)
        self.llama = self.set_peft_model_state_dict(self.llama, self.adapters_weights)

        # tokenizer
        self.tokenizer = LlamaTokenizer.from_pretrained(config.base_model)
        self.tokenizer.pad_token_id = 0  # 设置pad token
        self.tokenizer.padding_side = "left"  # 允许批量推理时左填充

        # 添加新token
        self.tokenizer.add_tokens(["<UserID>", "<TargetItemID>","<ConcatEmb>"])

        # 扩展模型的嵌入层以适应新的词汇表
        self.llama.resize_token_embeddings(len(self.tokenizer))
        self.llama.get_input_embeddings()

        # 获取词汇的 token 编码
        self.user_token = self.tokenizer.encode("<UserID>", add_special_tokens=False)
        self.tar_token = self.tokenizer.encode("<TargetItemID>", add_special_tokens=False)
        self.concat_token = self.tokenizer.encode("<ConcatEmb>", add_special_tokens=False)

        if config.sm == 'din':
            self.sm_model = DeepInterestNetwork(config)
            self.sm_checkpoint = torch.load(self.config.sm_checkpoint)
            try:
                self.sm_model.load_state_dict(self.sm_checkpoint)
            except RuntimeError:
                self.sm_model.load_state_dict(self.sm_checkpoint['sm_model'])
                
            print('协作模型加载参数：',self.config.sm_checkpoint)

        self.mlp_tar = MLP(input_dim=self.config.embedding_size, output_dim=4096)
        self.mlp_user = MLP(input_dim=self.config.embedding_size, output_dim=4096)
        # self.mlp_concat = MLP(input_dim=self.config.embedding_size*2, output_dim=4096)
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
        """
        保存模型的LoRA参数到指定文件。
    
        Args:
            filepath (str): 保存模型参数的文件路径。
        """
        # 获取模型的state_dict
        state_dict = self.llama.state_dict()
    
        # 过滤出LoRA相关的参数
        lora_state_dict = {k: v for k, v in state_dict.items() if "lora_" in k}
    
        # 保存LoRA参数到指定文件
        torch.save(lora_state_dict, filepath)

    def set_peft_model_state_dict(self, model, peft_model_state_dict, adapter_name="default"):
        """
        设置Peft模型的状态字典。

        Args:
            model ([`PeftModel`]): Peft模型实例。
            peft_model_state_dict (`dict`): Peft模型的状态字典。
            adapter_name (`str`): 适配器名称，默认为"default"。
        """
        # 直接将传入的状态字典赋值给state_dict
        state_dict = peft_model_state_dict

        # 初始化一个新的字典，用于存储调整后的状态
        peft_model_state_dict = {}
        # 定义参数前缀，用于识别LoRA层的参数
        parameter_prefix = "lora_"

        # 遍历状态字典中的每个键值对
        for k, v in state_dict.items():
            # 如果键中包含LoRA层的前缀
            if parameter_prefix in k:
                # 提取前缀后面的部分
                suffix = k.split(parameter_prefix)[1]
                # 如果提取的部分中包含点符号
                if "." in suffix:
                    # 替换点符号后的部分，将适配器名称加入到键中
                    suffix_to_replace = ".".join(suffix.split(".")[1:])
                    k = k.replace(suffix_to_replace, f"{adapter_name}.{suffix_to_replace}")
                else:
                    # 如果提取的部分中不包含点符号，直接在键的末尾加上适配器名称
                    k = f"{k}.{adapter_name}"
                # 将处理后的键值对加入新的状态字典
                peft_model_state_dict[k] = v
            else:
                # 如果键中不包含LoRA层的前缀，直接加入新的状态字典
                peft_model_state_dict[k] = v

        # 使用strict=False加载状态字典，这允许部分键不匹配
        model.load_state_dict(peft_model_state_dict, strict=False)

        # 返回模型
        return model

    # 预处理用于计算指标的logits
    def preprocess_logits_for_metrics(self, logits, input_ids):
        labels = input_ids.clone()
        labels_index = torch.argwhere(torch.bitwise_or(labels == 8241, labels == 3782))

        gold = torch.where(labels[labels_index[:, 0], labels_index[:, 1]] == 3782, 0, 1)
        labels_index[: , 1] = labels_index[: , 1] - 1
        logits = logits.softmax(dim=-1)
        
        logits= logits[labels_index[:, 0], labels_index[:, 1]][:,[3782, 8241]]

        # logits = torch.softmax(logits, dim = -1)
        return logits[:, 1][2::3], gold[2::3]

    def forward(self, input_ids, user, his_id, tar_id):
        target_embedding, user_embedding, output_emb = self.sm_model(his_id, tar_id, user)

        inputs_embeds = self.llama.get_input_embeddings()(input_ids)

        target_embedding = self.mlp_tar(target_embedding)
        user_embedding = self.mlp_user(user_embedding)

        # 查找 token_id 为 32000 的位置
        if self.config.load_in_8bit:
            inputs_embeds[input_ids == self.user_token[0]] = user_embedding
            inputs_embeds[input_ids == self.tar_token[0]] = target_embedding
            inputs_embeds[input_ids == self.concat_token[0]] = output_emb
            
        else:
            inputs_embeds[input_ids == self.user_token[0]] = user_embedding.half()
            inputs_embeds[input_ids == self.tar_token[0]] = target_embedding.half()

        outputs = self.llama(
            input_ids=None,  # 不需要传入input_ids
            inputs_embeds=inputs_embeds,
            use_cache=False,  # 不使用缓存
        )
        pre, label = self.preprocess_logits_for_metrics(outputs.logits, input_ids)

        if not self.config.load_in_8bit:
            pre = pre.float()

        return pre



