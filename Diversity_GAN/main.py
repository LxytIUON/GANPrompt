from loader import get_dataloader
from model.bert_generator import BertGenerator
from model.t5_generator import T5Generator
from model.discriminator import Discriminator
from model.llama_generator import llama_generator
from transformers import AutoTokenizer
from config import T5Config
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from tqdm import tqdm
import numpy as np
from utils import collate_fn, metric, calculate_distance, tensor2decimal, show_tsne
from torch.optim.lr_scheduler import StepLR, ExponentialLR

torch.autograd.set_detect_anomaly(True)

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


seed = 1024
def set_seed(seed):
    '''
    设置随机种子的函数，用于确保实验的可重复性。
    '''
    torch.manual_seed(seed)  
    torch.cuda.manual_seed(seed) 
    torch.cuda.manual_seed_all(seed)  


def train_step(config, epoch, step, generator, discriminator, dataloader, tokenizer):
    '''
    训练过程中的一个步骤，用于处理数据、运行模型、计算损失等。
    '''

    data, label = dataloader[0], dataloader[1]

    label = label.to(config.device)

    batch_enc, batch_attn = collate_fn(data, tokenizer, max_tokens = config.max_tokens)
    pooler_output = generator(batch_enc, batch_attn)
    pooler_output = pooler_output.float()  

    pred = discriminator(pooler_output)

    label_tensor = label.long()
    label_one_hot = torch.nn.functional.one_hot(label_tensor, num_classes=len(config.data_set)).float()
    pred = pred.float()
    label_one_hot = label_one_hot.float()
    BCE_loss = discriminator.loss(pred, label_one_hot)

    if epoch < config.train_discriminator_epoch:
        BCE_loss.backward()
        discriminator.optimizer.step()
        discriminator.optimizer.zero_grad()

        return pred, label, BCE_loss, 0, 0, 0, 0, pooler_output

    else:
        if step % 2 == 0:
            distance = calculate_distance(pooler_output, label, config)
            KL, TV, JS, cos = distance['KL'], distance['TV'], distance['JS'], distance['cos']
            cos = torch.abs(cos)

            if config.BCE == 'pos':
                g_loss = (config.cos_weight * (cos + 1) / 2 + config.js_weight * (1 - JS)) +  BCE_loss
            elif config.BCE == 'neg':
                g_loss = (config.cos_weight * (cos + 1) + (1 - JS)) + (1-BCE_loss)
            nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0, norm_type=2)
            g_loss.backward()
            generator.optimizer.step()
            generator.optimizer.zero_grad()


            return pred, label, BCE_loss, KL, TV, JS, cos, pooler_output
        else:
            # Train Discriminator
            d_loss = BCE_loss

            d_loss.backward()
            discriminator.optimizer.step()
            discriminator.optimizer.zero_grad()

            return pred, label, BCE_loss, 0, 0, 0, 0, pooler_output

def train(config, generator, discriminator, dataloader, tokenizer):
    print("Start Training...")

    datas = []

    for epoch in range(config.epochs):
        nowtime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print("==========" + "epoch: ", epoch, "==========" * 3 + "%s" % nowtime + "==========" * 3)
        log_file = config.log_path + '/train.csv'
        distances = {'KL': 0, 'JS': 0, 'TV': 0, 'cos': 0, 'G_train_step':1}

        emb_lists = {} 
        for label, data_name in config.data_labels.items():
            emb_lists[data_name.replace(".csv", "")] = []

        auc = 0
        train_loss = 0
        all_preds = []
        all_labels = []
        for step, data in enumerate(dataloader):

            pred, labels, BCE_loss, KL, TV, JS, cos, emb = train_step(config, epoch, step, generator, discriminator, data, tokenizer)
            train_loss += BCE_loss
            if KL != 0 and TV != 0 and JS != 0 and cos != 0:
                distances['KL'] += KL.detach().cpu()
                distances['TV'] += TV.detach().cpu()
                distances['JS'] += JS.detach().cpu()
                distances['cos'] += cos.detach().cpu()
                distances['G_train_step'] += 1

            emb = emb.detach().cpu()
            pred = pred.detach().cpu()
            labels = labels.detach().cpu()

            all_preds.append(pred)
            all_labels.append(labels)

            for i in range(len(labels)):
                cate = config.data_labels[labels[i].item()]
                emb_lists[cate.replace(".csv", "")].append(emb[i])

            if (step+1) % config.interval == 0 and step > 0:
                nowtime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                auc, acc, precision, recall, f1 = metric(all_labels, all_preds)

                mean_KL = distances['KL'] / distances['G_train_step']
                mean_JS = distances['JS']/distances['G_train_step']
                mean_TV = distances['TV']/distances['G_train_step']
                mean_cos = distances['cos']/distances['G_train_step']

                print("%s" % nowtime,
                      "epoch {:d} , step {:d} , BCE_loss: {:.4f}, \nMetric: auc: {:.4f}, acc: {:.4f}, precision: {:.4f}, recall: {:.4f}, f1: {:.4f}, \n Distance: KL: {:.4f}, TV: {:.4f}, JS: {:.4f}, cos: {:.4f}, "
                      .format(epoch+1, step, train_loss / (step + 1), auc, acc, precision, recall, f1, mean_KL, mean_JS, mean_TV, mean_cos))
                print('--------'*10)
            
                bce_loss = train_loss / (step + 1 - distances['G_train_step'])

                if epoch < config.train_discriminator_epoch and auc > 0.8:
                    break

        datas.append([epoch, bce_loss, round(auc, 4), round(acc,4), round(precision,4), round(recall,4), round(f1,4), mean_KL, mean_JS, mean_TV, mean_cos])
        log_df = pd.DataFrame(datas, columns=['epoch', 'bce_loss', 'auc', 'acc', 'precision', 'recall', 'f1', 'KL', 'TV', 'JS', 'cos'])
        log_df.to_csv(log_file, index=False)

        if epoch >= config.train_discriminator_epoch:
            torch.save(generator.state_dict(), config.checkpoint_path + "g_{}.pth".format(epoch + 1))

    return 0


def main():
    config = T5Config()

    model_name = config.model_name
    device = config.device

    log_path = config.log_path

    if not os.path.exists(log_path):
        os.makedirs(log_path)
        os.makedirs(config.checkpoint_path)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    generator = T5Generator(model_name, device).to(device=device)

    discriminator = Discriminator(config).to(device = device)

    generator.optimizer = optim.Adam(generator.parameters(), lr = config.learning_rate_g)
    discriminator.optimizer = optim.Adam(discriminator.parameters(), lr = config.learning_rate_d)
    discriminator.scheduler_exp = ExponentialLR(discriminator.optimizer, gamma=0.99)

    discriminator.loss = nn.BCELoss()

    dataloader, config = get_dataloader(config)

    print(config)

    train(config, generator, discriminator, dataloader, tokenizer)


if __name__ == '__main__':
    set_seed(seed)
    main()
    