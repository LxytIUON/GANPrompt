from torch.utils.data import Dataset, DataLoader, Sampler
import numpy as np
import json
import torch


class JsonDataset(Dataset):
    def __init__(self, file_path, tokenizer):
        with open(file_path, 'r') as file:
            self.data = json.load(file)
            self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        user_id = torch.tensor(int(item['user_id']), dtype=torch.long)
        his_ids = torch.tensor(item['his_id'], dtype=torch.long)
        tar_id = torch.tensor(int(item['target_id']), dtype=torch.long)
        label = torch.tensor(int(item['lab']), dtype=torch.float)

        prompt = f"""Instruction:
{item["instruction"]}

### Input:
{item["input"]} Also refer to the opinion from experts: <ConcatEmb>.

### Response:
{item["output"]}"""

        labe_text = item["output"]

        text_token = self.tokenizer(prompt, truncation=True, padding='max_length', max_length=536, return_tensors=None)
        input_ids = torch.tensor(text_token["input_ids"])
        eos_token = torch.tensor([self.tokenizer.eos_token_id])
        input_ids = torch.cat([input_ids, eos_token])

        return prompt, user_id, his_ids, tar_id, label, labe_text, input_ids
    


class GroupSampler(Sampler):
    def __init__(self, data_source, group_size, num_samples, shuffle=False):
        self.data_source = data_source
        self.group_size = group_size
        self.num_samples = num_samples
        self.shuffle = shuffle
        self.num_groups = max(1, num_samples // group_size)
        self.group_indices = list(range(0, len(data_source), group_size))

    def __iter__(self):
        np.random.shuffle(self.group_indices)
        selected_groups = self.group_indices[:self.num_groups]
        indices = []
        for idx in selected_groups:
            indices.extend(range(idx, min(idx + self.group_size, len(self.data_source))))
        if self.shuffle:
            np.random.shuffle(indices)
        return iter(indices)

    def __len__(self):
        return self.num_samples


def get_dataloader(config, mode,tokenizer):
    if mode == 'train':
        file_path = config.train_data
    elif mode == 'test':
        file_path = config.test_data

    dataset = JsonDataset(file_path, tokenizer)
    

    if mode == 'train':
        if config.group_samper:
            print('train data num:',len(dataset), '  steps:',int(config.train_num/config.train_batch_size))
            group_sampler = GroupSampler(dataset, config.train_group_size, config.train_num)
            dataloader = DataLoader(dataset, batch_size=config.train_batch_size, sampler=group_sampler, pin_memory=True,
                                    num_workers=1, drop_last=False)
        else:
            print('train data num:',len(dataset), '  steps:',int(len(dataset)/config.train_batch_size))
            dataloader = DataLoader(dataset, batch_size=config.train_batch_size, shuffle=False, pin_memory=True,
                                    num_workers=1, drop_last=False)
    elif mode == 'test':
        if config.group_samper:
            print('total test data num:',len(dataset), '  samlple test num:', config.test_num,'  steps:',int(config.test_num/config.test_batch_size))
            group_sampler = GroupSampler(dataset, config.test_group_size, config.test_num)
            dataloader = DataLoader(dataset, batch_size=config.test_batch_size, sampler=group_sampler, pin_memory=True,
                                    num_workers=1, drop_last=False)
        else:
            print('test data num:',len(dataset), '  steps:',int(len(dataset)/config.test_batch_size))
            dataloader = DataLoader(dataset, batch_size=config.test_batch_size, shuffle=False, pin_memory=True,
                                    num_workers=1, drop_last=False)

    return dataloader
