#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   hf_dataset.py
@Time    :   2025/09/30 12:13:40
@Author  :   Pengcheng Lu 
@Version :   1.0
@Contact :   lupengcheng.1007@bytedance.com
@Desc    :   None
'''
import os
from typing import List, Union
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import AutoProcessor, AutoTokenizer
from ..utils.configs import config as cfg
from ..utils.hf_download import download_from_hf


class HFDataset(Dataset):

    def __init__(self,
                 dataset_args: List[str],
                 split: str = None,
                 processor: Union[AutoProcessor, AutoTokenizer] = None,
                 use_hf_download: bool = True):
        self.repo_id = dataset_args[0]
        self.processor = processor
        if use_hf_download:
            download_from_hf(self.repo_id, repo_type="dataset", resume_download=True)
            self.dataset_path = os.path.join(cfg.get("DATASET_ROOT", "./datasets"), self.repo_id)
        else:
            if not os.path.exists(self.dataset_path):
                os.makedirs(self.dataset_path, exist_ok=True)
        self.dataset = load_dataset(*dataset_args, split=split, cache_dir=self.dataset_path)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]
