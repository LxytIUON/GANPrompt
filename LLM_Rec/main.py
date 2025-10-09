import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

import os

import datetime
from tqdm import tqdm
import pandas as pd
from transformers import LlamaTokenizer
from transformers import get_cosine_schedule_with_warmup 

from col_model.col_llama3 import CoLLama2Rec
from config import Collm_Config
from loader import get_dataloader
from utils import cal_metric_mind, group_predictions, save_preds_labels,  load_mlp_parameters
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

def train_step(config, model, dataloader, tokenizer):
    model.train()

    prompt, user, his_ids, tar_id, label, labe_text, input_ids = dataloader

    # loss
    pre = model(input_ids.to(config.device), user.to(config.device), his_ids.to(config.device), tar_id.to(config.device))
    loss = model.loss_fn(pre, label.to(device=config.device).float())

    loss.backward()
    model.optimizer.step()
    model.optimizer.zero_grad()              

    return pre, label, loss, user


def valid_step(config, model, dataloader, tokenizer):
    model.eval()
    with torch.no_grad():
        prompt, user, his_ids, tar_id, label, labe_text, input_ids = dataloader

        pre = model(input_ids.to(config.device), user.to(config.device), his_ids.to(config.device), tar_id.to(config.device))

        loss = model.loss_fn(pre, label.to(device=config.device))

        return pre, label, loss, user


def train(config, model, tokenizer, train_loader=None, test_loader=None):
    if not os.path.exists(config.log_path):
        os.makedirs(config.log_path)
        os.makedirs(config.log_path + '/checkpoints/')

    with open(config.log_path + '/config.txt', 'w') as file:
        # 写入类的属性到文件
        for attr in dir(config):
            if not attr.startswith('__') and not callable(getattr(config, attr)):
                value = getattr(config, attr)
                file.write(f"{attr}: {value}\n")

    dfhistory = pd.DataFrame(columns=['auc', 'hit@1', 'hit@3', 'hit@5', 'ndcg@1', 'ndcg@3','ndcg@5', 'mrr@1', 'mrr@3', 'mrr@5'])

    if config.train_continue:
        strat_epoch = config.train_continue
    else:
        strat_epoch = 0
        
    for epoch in range(strat_epoch, config.epochs):
        if config.group_samper:
            train_loader = get_dataloader(config, 'train', tokenizer)
            test_loader = get_dataloader(config, 'test', tokenizer)
            
        nowtime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print("==========" + "epoch: ", epoch + 1, "==========" * 3 + "%s" % nowtime + "==========" * 3)


        total_loss = 0

        preds_dict = {}
        labels_dict = {}
        for step, dataloader in tqdm(enumerate(train_loader)):
        # for step, dataloader in enumerate(train_loader):
            pre, label, loss, user = train_step(config, model, dataloader, tokenizer)
            pre = pre.cpu().detach().numpy()
            label = label.cpu().detach().numpy()
            total_loss += loss.cpu().detach().numpy()

            preds_dict, labels_dict = group_predictions(preds_dict, labels_dict, user, pre, label)

        res = cal_metric_mind(preds_dict, labels_dict)
        if config.mlp:
            model.save_mlp_parameters(config.checkpoint_path + '/model_' + str(epoch + 1) + '_mlp.pth')
        if config.lora:
            model.save_lora_parameters(config.checkpoint_path + '/model_' + str(epoch + 1) + '_lora.pth')
        if config.sm_train:
            model.save_sm_parameters(config.checkpoint_path + '/model_' + str(epoch + 1) + '_sm.pth')

def main():
    config = Collm_Config()

    model = CoLLama2Rec(config).to(device=config.device)
    tokenizer = model.tokenizer


    optimizer_parameters = []
    for name, param in model.named_parameters():
        if config.mlp:
            if 'mlp_tar' in name or 'mlp_user' in name:
                optimizer_parameters.append(param)

        if config.lora:
            if 'lora' in name:
                optimizer_parameters.append(param)

        if config.sm_train:
            if 'sm' in name:
                optimizer_parameters.append(param)



    model.optimizer = optim.AdamW(optimizer_parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    model.loss_fn = nn.BCELoss()

    train_dataloader = get_dataloader(config, 'train', tokenizer)
    test_dataloader = get_dataloader(config, 'test', tokenizer)

    if config.train_continue:
        model = load_mlp_parameters(model, config.mlp_checkpoint)

    train(config, model, tokenizer, train_dataloader, test_dataloader)


if __name__ == '__main__':
    seed = 1024
    torch.manual_seed(seed)  
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  

    main()