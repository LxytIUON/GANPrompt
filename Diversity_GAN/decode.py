import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm
import pandas as pd
from collections import Counter
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import numpy as np

def distinct_n(texts, n=1):
    n_grams = [tuple(text[i:i+n]) for text in texts for i in range(len(text)-n+1)]
    unique_n_grams = set(n_grams)
    return len(unique_n_grams) / len(n_grams) if n_grams else 0

def self_bleu(texts, n_gram=2):
    scores = []
    smoothie = SmoothingFunction().method1  
    for i, text in enumerate(texts):
        references = [t.split() for j, t in enumerate(texts) if i != j]
        score = sentence_bleu(references, text.split(), weights=[1.0/n_gram]*n_gram, smoothing_function=smoothie)
        scores.append(score)
    return np.mean(scores)

def jaccard_similarity(text1, text2):
    set1 = set(text1.split())
    set2 = set(text2.split())
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    return len(intersection) / len(union) if union else 0

def cat_div(decode_df):
    ori_title = decode_df['Original Text'].tolist()
    de_title = decode_df['Decoded title'].tolist()

    distinct_1_ori = distinct_n(ori_title, n=1)
    distinct_2_ori = distinct_n(ori_title, n=2)

    distinct_1_de = distinct_n(de_title, n=1)
    distinct_2_de = distinct_n(de_title, n=2)

    self_bleu_score_ori = self_bleu(ori_title, n_gram=2)

    self_bleu_score_de = self_bleu(de_title, n_gram=2)

    jaccard_scores = [jaccard_similarity(ori, de) for ori, de in zip(ori_title, de_title)]
    average_jaccard_similarity = np.mean(jaccard_scores)

    print(f"Original Text Distinct-1: {distinct_1_ori}")
    print(f"Original Text Distinct-2: {distinct_2_ori}")
    print(f"Decoded title Distinct-1: {distinct_1_de}")
    print(f"Decoded title Distinct-2: {distinct_2_de}")
    print(f"Original Text Self-BLEU: {self_bleu_score_ori}")
    print(f"Decoded title Self-BLEU: {self_bleu_score_de}")
    print(f"Average Jaccard Similarity between Original Text and Decoded title: {average_jaccard_similarity}")


def t5_decode(tokenizer, model, device, data_domain, data_name, data):
    model.eval()
    results = []
    with torch.no_grad():
        target_data = data[data_domain]
        asin_list = data['asin']
        
        for i in tqdm(range(len(data))):
            text = target_data[i]
            asin = asin_list[i]

            text = text

            token = tokenizer(text, padding=True, return_tensors='pt')
            input_ids = token['input_ids'].to(device)

            decode_ids = model.generate(input_ids=input_ids, max_length=20, num_beams=5, early_stopping=True)

            decoded_text = tokenizer.decode(decode_ids[0], skip_special_tokens=True)

            counts = torch.bincount(decode_ids[0])
            if (counts >= 5).any() or len(decoded_text) <= 5:
                decoded_text = text
            result = [asin, text, str(decoded_text)]
            results.append(result)


    results_df = pd.DataFrame(results, columns = ['asin','Original Text','Decoded title'])
    results_df.to_csv('/home/lixy134/data/'+data_name + '/' +data_name +'_'+ data_domain+'.csv', index=False)
    return results_df

if __name__ == '__main__':

    device = 'cuda:0'
    data_name = 'Books'#'Sports_and_Outdoors'#'Toys_and_Games'#'Beauty' #
    if data_name == 'Beauty':
        GAN_checkpoint = '/home/lxy/work/ML/GAN_Prompt_Rec/Diversity_GAN/log/new_T5/posBCE[Beauty]<dir_title><dir_description>_attr5/checkpoints/g_8.pth'
    elif data_name == 'Toys_and_Games':
        GAN_checkpoint = '/home/lixy134/Diversity_GAN/log/new_T5/posBCE[Toys_and_Games]<dir_title><dir_description>_attr5/checkpoints/g_10.pth'
    elif data_name == 'Sports_and_Outdoors':
        GAN_checkpoint = '/home/lixy134/Diversity_GAN/log/new_T5/posBCE[Sports_and_Outdoors]<dir_title><dir_description>_attr5/checkpoints/g_5.pth'
    elif data_name == 'Books':
        GAN_checkpoint = '/home/lixy134/Diversity_GAN/log/new_T5/posBCE[Books]<dir_title><dir_description>_attr5/checkpoints/g_3.pth'
    

    data_file = '/home/lixy134/data/' + data_name  + '/meta_cold_recode.csv'
    data_domain = 'title'

    model_name ="/home/lixy134/data/t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    
    GAN_state = torch.load(GAN_checkpoint)
    GAN_state = {key.replace('T5.', ''): value for key, value in GAN_state.items()}
    model.load_state_dict(GAN_state)

    data = pd.read_csv(data_file)

    decode_data = t5_decode(tokenizer, model, device, data_domain, data_name, data)

    cat_div(decode_data)


