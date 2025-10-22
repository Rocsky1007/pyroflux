#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   test_hf_dataset.py
@Time    :   2025/09/30 14:21:49
@Author  :   Pengcheng Lu 
@Version :   1.0
@Contact :   lupengcheng.1007@bytedance.com
@Desc    :   None
'''
from pyroflux.datasets.hf_dataset import HFDataset
import pdb

dataset = HFDataset(["Salesforce/wikitext", "wikitext-2-v1"])
pdb.set_trace()
print(len(dataset))