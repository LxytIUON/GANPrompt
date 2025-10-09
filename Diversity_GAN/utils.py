import torch
import numpy as np


def collate_fn(train_sentence, tokenizer, max_tokens):
    encode_dict = tokenizer.batch_encode_plus(train_sentence, add_special_tokens=True, padding='max_length', max_length=max_tokens,
                truncation=True, pad_to_max_length=True,return_attention_mask=True,return_tensors='pt',return_length=True)
    batch_enc = encode_dict.input_ids
    batch_attn = encode_dict.attention_mask
    return batch_enc, batch_attn

def tensor2decimal(tensor, decimals):
  return np.round(tensor.cpu().detach().numpy(), decimals)

from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support

def metric(all_labels, all_preds):
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    auc = roc_auc_score(all_labels.numpy(), all_preds.numpy(), multi_class='ovo')

    all_preds = torch.argmax(all_preds, dim=1)

    acc = accuracy_score(all_labels.numpy(), all_preds.numpy())

    precision, recall, f1, _ = precision_recall_fscore_support(all_labels.numpy(), all_preds.numpy(), average='weighted', zero_division=0)

    return auc, acc, precision, recall, f1


def kl_divergence(x, y):
    return torch.nanmean(torch.kl_div(x.log(), y))

def js_divergence(x, y, epsilon=1e-8):
    x = torch.clamp(x, min=epsilon, max=1)  
    y = torch.clamp(y, min=epsilon, max=1)  

    m = 0.5 * (x + y)
    m = torch.clamp(m, min=epsilon) 

    kl_div_x = torch.kl_div(m.log(), x, reduction=0)
    kl_div_y = torch.kl_div(m.log(), y, reduction=0)

    js = 0.5 * (torch.nanmean(kl_div_x) + torch.nanmean(kl_div_y))
    return js

def tv_distance(x, y):
    return 0.5 * torch.mean(torch.abs(x - y))

def cosine_similarity(x, y):
    return torch.mean(torch.nn.CosineSimilarity(dim=0)(x, y))

def hellinger_distance(x, y):
    return 1 / torch.sqrt(torch.tensor(2.0)) * torch.norm(torch.sqrt(x) - torch.sqrt(y))

def calculate_distance(emb, labels, config):
    distances = {'KL': torch.tensor(0.0, device=config.device),
                 'JS': torch.tensor(0.0, device=config.device),
                 'TV': torch.tensor(0.0, device=config.device),
                 'cos': torch.tensor(0.0, device=config.device)}

    unique_labels = torch.unique(labels)
    label_emb_dict = {label.item(): emb[labels == label] for label in unique_labels}

    count = 0
    label_list = list(label_emb_dict.keys())
    num_labels = len(label_list)

    for i in range(num_labels):
        for j in range(i + 1, num_labels):
            emb_i = label_emb_dict[label_list[i]]
            emb_j = label_emb_dict[label_list[j]]

            min_size = min(emb_i.size(0), emb_j.size(0))
            emb_i = emb_i[:min_size]
            emb_j = emb_j[:min_size]

            kl_dist = kl_divergence(emb_i, emb_j).mean()
            js_dist = js_divergence(emb_i, emb_j).mean()
            tv_dist = tv_distance(emb_i, emb_j).mean()
            cos_dist = cosine_similarity(emb_i, emb_j).mean()

            distances['KL'] += kl_dist
            distances['JS'] += js_dist
            distances['TV'] += tv_dist
            distances['cos'] += cos_dist
            count += 1

    total_counts = torch.tensor(count, dtype=torch.float32)
    distances = {dist: total / total_counts for dist, total in distances.items()}

    return distances


import seaborn as sns
import pandas as pd
from sklearn.manifold import TSNE
import random
import torch
import os
import matplotlib.pyplot as plt

def show_tsne(emb_lists, config, show_num):
    all_embs = []
    all_labels = []

    for label, embs in emb_lists.items():
        if len(embs) > config.show_num:
            sampled_embs = random.sample(embs, config.show_num)
        else:
            sampled_embs = embs

        all_embs.extend(sampled_embs)
        all_labels.extend([label] * len(sampled_embs))

    all_embs_tensor = torch.stack(all_embs).numpy()
    tsne = TSNE(n_components=2, random_state=42)
    tsne_result = tsne.fit_transform(all_embs_tensor)

    df = pd.DataFrame(tsne_result, columns=['Component 1', 'Component 2'])
    df['Label'] = all_labels

    plt.figure(figsize=(10, 8))
    ax = sns.scatterplot(x='Component 1', y='Component 2', hue='Label',
                         palette=sns.color_palette("hsv", len(set(all_labels))), data=df, legend=False)


    ax.set_xlabel('')  
    ax.set_ylabel('')  

    ax.tick_params(axis='both', which='major', labelsize=14)

    save_path = os.path.join(config.log_path, f'{show_num}.png')
    plt.savefig(save_path, format='png', dpi=300) 

    plt.show()