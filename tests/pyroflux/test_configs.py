#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   test_configs.py
@Time    :   2025/09/30 14:21:43
@Author  :   Pengcheng Lu 
@Version :   1.0
@Contact :   lupengcheng.1007@bytedance.com
@Desc    :   None
'''
from pyroflux.utils.configs import config as cfg


print(cfg['CKPT_ROOT'])
print(cfg.CKPT_ROOT)
print(cfg.get("DATASET_ROOT", "./datasets"))