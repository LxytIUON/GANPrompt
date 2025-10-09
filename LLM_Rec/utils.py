import numpy as np
from sklearn.metrics import roc_auc_score

def hit_score(y_true, y_score, k=10):
    order = np.argsort(y_score)[::-1]
    y_true = np.take(y_true, order[:k])
    return np.sum(y_true)

def dcg_score(y_true, y_score, k=10):
    order = np.argsort(y_score)[::-1]
    y_true = np.take(y_true, order[:k])
    gains = 2 ** y_true - 1
    discounts = np.log2(np.arange(len(y_true)) + 2)
    return np.sum(gains / discounts)

def ndcg_score(y_true, y_score, k=10):
    best = dcg_score(y_true, y_true, k)
    actual = dcg_score(y_true, y_score, k)
    return actual / best

def mrr_score(y_true, y_score, k=10):
    order = np.argsort(y_score)[::-1]
    y_true = np.take(y_true, order[:k])
    rr_score = y_true / (np.arange(len(y_true)) + 1)
    # 防止除以零的情况
    if np.sum(y_true) == 0:
        return 0.0
    return np.sum(rr_score) / np.sum(y_true)


def cal_metric_mind(preds, labels):
    all_auc = []
    all_hit_1 = []
    all_hit_3 = []
    all_hit_5 = []
    all_ndcg_1 = []
    all_ndcg_3 = []
    all_ndcg_5 = []
    all_mrr_1 = []
    all_mrr_3 = []
    all_mrr_5 = []

    for imp, all_imp_preds in preds.items():
        for i in range(int(len(all_imp_preds)/10)):
            imp_preds = all_imp_preds[10*i:10*i+9]
            imp_labels = labels[imp][10*i:10*i+9]

            auc = roc_auc_score(y_true=imp_labels, y_score=imp_preds)
            mrr_1 = mrr_score(y_true=imp_labels, y_score=imp_preds, k=1)
            mrr_3 = mrr_score(y_true=imp_labels, y_score=imp_preds, k=3)
            mrr_5 = mrr_score(y_true=imp_labels, y_score=imp_preds, k=5)
            hit_1 = hit_score(y_true=imp_labels, y_score=imp_preds, k=1)
            hit_3 = hit_score(y_true=imp_labels, y_score=imp_preds, k=3)
            hit_5 = hit_score(y_true=imp_labels, y_score=imp_preds, k=5)
            ncg_1 = ndcg_score(y_true=imp_labels, y_score=imp_preds, k=1)
            ncg_3 = ndcg_score(y_true=imp_labels, y_score=imp_preds, k=3)
            ncg_5 = ndcg_score(y_true=imp_labels, y_score=imp_preds, k=5)
            
            all_auc.append(auc)
            all_hit_1.append(hit_1)
            all_hit_3.append(hit_3)
            all_hit_5.append(hit_5)
            all_ndcg_1.append(ncg_1)
            all_ndcg_3.append(ncg_3)
            all_ndcg_5.append(ncg_5)
            all_mrr_1.append(mrr_1)
            all_mrr_3.append(mrr_3)
            all_mrr_5.append(mrr_5)

    res = dict()
    res['auc'] = np.mean(all_auc)
    res['hit@1'] = np.mean(all_hit_1)
    res['hit@3'] = np.mean(all_hit_3)
    res['hit@5'] = np.mean(all_hit_5)
    res['ndcg@1'] = np.mean(all_ndcg_1)
    res['ndcg@3'] = np.mean(all_ndcg_3)
    res['ndcg@5'] = np.mean(all_ndcg_5)
    res['mrr@1'] = np.mean(all_mrr_1)
    res['mrr@3'] = np.mean(all_mrr_3)
    res['mrr@5'] = np.mean(all_mrr_5)

    res['auc_std'] = np.std(all_auc, ddof=1)/np.sqrt(len(all_auc))
    res['hit@1_std'] = np.std(all_hit_1, ddof=1)/np.sqrt(len(all_auc))
    res['hit@3_std'] = np.std(all_hit_3, ddof=1)/np.sqrt(len(all_auc))
    res['hit@5_std'] = np.std(all_hit_5, ddof=1)/np.sqrt(len(all_auc))
    res['ndcg@1_std'] = np.std(all_ndcg_1, ddof=1)/np.sqrt(len(all_auc))
    res['ndcg@3_std'] = np.std(all_ndcg_3, ddof=1)/np.sqrt(len(all_auc))
    res['ndcg@5_std'] = np.std(all_ndcg_5, ddof=1)/np.sqrt(len(all_auc))
    res['mrr@1_std'] = np.std(all_mrr_1, ddof=1)/np.sqrt(len(all_auc))
    res['mrr@3_std'] = np.std(all_mrr_3, ddof=1)/np.sqrt(len(all_auc))
    res['mrr@5_std'] = np.std(all_mrr_5, ddof=1)/np.sqrt(len(all_auc))

    return res

import pickle
def save_preds_labels(preds, labels, preds_filename='preds.pkl', labels_filename='labels.pkl'):
    with open(preds_filename, 'wb') as f:
        pickle.dump(preds, f)
    with open(labels_filename, 'wb') as f:
        pickle.dump(labels, f)


def group_predictions(preds_dict, labels_dict, user, preds, labels):
    for i, imp in enumerate(user):
        item_key = imp.item()  # 获取项键值
        if item_key not in preds_dict:
            preds_dict[item_key] = []
            labels_dict[item_key] = []
        preds_dict[item_key].append(preds[i])
        labels_dict[item_key].append(labels[i])

    return preds_dict, labels_dict

import pickle
def save_preds_labels(preds, labels, preds_filename='preds.pkl', labels_filename='labels.pkl'):
    with open(preds_filename, 'wb') as f:
        pickle.dump(preds, f)
    with open(labels_filename, 'wb') as f:
        pickle.dump(labels, f)


import torch
def load_mlp_parameters(model, filepath):

    saved_state = torch.load(filepath, map_location=model.device)

    model.mlp_tar.load_state_dict(saved_state['mlp_tar'])
    model.mlp_user.load_state_dict(saved_state['mlp_user'])
    model.mlp_concat.load_state_dict(saved_state['mlp_concat'])

    return model
