#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   utils.py
@Time    :   2025/09/29 14:30:11
@Author  :   Pengcheng Lu 
@Version :   1.0
@Contact :   lupengcheng.1007@bytedance.com
@Desc    :   None
'''
import re
import random
from typing import Any, Dict, List, Set
import numpy as np
from pretteytable import PrettyTable
import torch
import torch.distributed as dist
from transformers import set_seed, TrainingArguments
from .logger import logger


def setup_seed(seed: int):
    """
    Sets the random seed for reproducibility across all relevant libraries.

    Args:
        seed (int): The seed value to use.
    """
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # Set cudnn to be deterministic, which can slightly slow down training
    # but ensures reproducibility.
    try:
        torch.backends.cudnn.deterministic = True
        logger.info("Set seed successfully.")
    except Exception:
        logger.warning("Could not set `torch.backends.cudnn.deterministic` to True.")


def print_trainable_params(model: torch.nn.Module):
    """
    Prints a summary of trainable parameters in a neat table, grouped by layer.

    Args:
        model (torch.nn.Module): The model to inspect.
    """
    if dist.get_rank() == 0:
        trainable_params = [k for k, v in model.named_parameters() if v.requires_grad]
        trainable_params_group = {}
        for para in trainable_params:
            layer_num = re.findall(r"layers.(\d+)\.", para)
            block_num = re.findall(r"blocks.(\d+)\.", para)
            if layer_num:
                cur_layer = int(layer_num[0])
                if (para.replace("layers." + layer_num[0], "layers.*") not in trainable_params_group):
                    trainable_params_group[para.replace("layers." + layer_num[0], "layers.*")] = layer_num[0]
                elif cur_layer > int(trainable_params_group[para.replace("layers." + layer_num[0], "layers.*")]):
                    trainable_params_group[para.replace("layers." + layer_num[0], "layers.*")] = layer_num[0]
            elif block_num:
                cur_layer = int(block_num[0])
                if (para.replace("blocks." + block_num[0], "blocks.*") not in trainable_params_group):
                    trainable_params_group[para.replace("blocks." + block_num[0], "blocks.*")] = block_num[0]
                elif cur_layer > int(trainable_params_group[para.replace("blocks." + block_num[0], "blocks.*")]):
                    trainable_params_group[para.replace("blocks." + block_num[0], "blocks.*")] = block_num[0]
            else:
                trainable_params_group[para] = "0"
        table = PrettyTable(["Parameter Name", "Max Layer Number"])
        for key in trainable_params_group.keys():
            table.add_row([key, str(int(trainable_params_group[key]) + 1)])

        print(table)
        total_num = sum([v.numel() for k, v in model.named_parameters()])
        trainable_num = sum([v.numel() for k, v in model.named_parameters() if v.requires_grad])
        print("Total: {:.2f}M".format(total_num / 1e6))
        print("Trainable: {:.2f}M".format(trainable_num / 1e6))


def find_all_linear_names(model: torch.nn.Module, freeze_vision_tower: bool) -> List[str]:
    """
    Finds all linear layer names suitable for LoRA adaptation.

    Args:
        model (torch.nn.Module): The model to inspect.
        freeze_vision_tower (bool): If True, excludes vision-related modules.

    Returns:
        List[str]: A list of module names to target with LoRA.
    """
    cls = torch.nn.Linear
    lora_module_names: Set[str] = set()

    # Keywords to identify vision-related components
    multimodal_keywords = ["visual", "vision_model"] if freeze_vision_tower else []

    for name, module in model.named_modules():
        # Skip vision modules if they are frozen
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue

        if isinstance(module, cls):
            names = name.split(".")
            # Get the last part of the name (e.g., "q_proj" from "model.layers.0.attn.q_proj")
            lora_module_names.add(names[-1])

    # Commonly excluded modules for stability or efficiency
    if "lm_head" in lora_module_names:
        lora_module_names.remove("lm_head")
    if "embed_tokens" in lora_module_names:
        lora_module_names.remove("embed_tokens")

    return list(lora_module_names)


def get_optimizer_groups(model: torch.nn.Module, training_args: TrainingArguments) -> List[Dict[str, Any]]:
    """
    Creates optimizer parameter groups with different learning rates and weight decay settings.
    Specifically, it separates decoder parameters from the rest of the model.

    Args:
        model (torch.nn.Module): The model to configure.
        training_args (TrainingArguments): Arguments containing learning rates and weight decay.

    Returns:
        List[Dict]: A list of parameter groups for the optimizer.
    """
    no_decay = ["bias", "LayerNorm.weight"]

    # Identifiers for decoder modules (e.g., in CORAL/MAE models)
    decoder_keywords = ("q2p_decoder", "p2q_decoder")

    optimizer_grouped_parameters = []

    # --- 1. Decoder Parameters (With Weight Decay) ---
    optimizer_grouped_parameters.append({
        "params": [
            p for n, p in model.named_parameters()
            if any(k in n for k in decoder_keywords) and not any(nd in n for nd in no_decay)
        ],
        "lr": training_args.decoder_lr,
        "weight_decay": training_args.weight_decay,
    })

    # --- 2. Decoder Parameters (Without Weight Decay) ---
    optimizer_grouped_parameters.append({
        "params": [
            p for n, p in model.named_parameters()
            if any(k in n for k in decoder_keywords) and any(nd in n for nd in no_decay)
        ],
        "lr": training_args.decoder_lr,
        "weight_decay": 0.0,
    })

    # --- 3. Other Parameters (With Weight Decay) ---
    optimizer_grouped_parameters.append({
        "params": [
            p for n, p in model.named_parameters()
            if not any(k in n for k in decoder_keywords) and not any(nd in n for nd in no_decay)
        ],
        "lr": training_args.learning_rate,
        "weight_decay": training_args.weight_decay,
    })

    # --- 4. Other Parameters (Without Weight Decay) ---
    optimizer_grouped_parameters.append({
        "params": [
            p for n, p in model.named_parameters()
            if not any(k in n for k in decoder_keywords) and any(nd in n for nd in no_decay)
        ],
        "lr": training_args.learning_rate,
        "weight_decay": 0.0,
    })

    # Filter out any groups that are empty
    return [group for group in optimizer_grouped_parameters if group["params"]]
