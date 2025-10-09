import pandas as pd
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader


def get_dataloader(config):
    '''
    Input:
        config
    Return:
        dataloader
    '''

    label = 0.0
    dataframes = []
    data_labels = {}
    for data_file in config.data_set:
        data_labels[label] = data_file
        df = pd.read_csv('/home/lixy134/GANPrompt/data/diversity_gan_data/'+data_file, header = None)
        df['label'] = label  
        label = label + 1.0
        dataframes.append(df)
    combined_df = pd.concat(dataframes, ignore_index=True)
    
    print(data_labels)

    config.data_labels = data_labels

    data = combined_df.values.tolist()

    config.data_num = len(data)
    config.step_num = len(data)//config.batch_size
    dataloader = DataLoader(data, batch_size=config.batch_size, shuffle=True, pin_memory=True, num_workers=1, drop_last=False)

    config.show_step = config.interval = (len(data)//config.batch_size)//config.show

    return dataloader, config
