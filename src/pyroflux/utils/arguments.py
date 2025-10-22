#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   arguments.py
@Time    :   2025/09/29 19:22:01
@Author  :   Pengcheng Lu 
@Version :   1.0
@Contact :   lupengcheng.1007@bytedance.com
@Desc    :   None
'''
from typing import Optional, List
from dataclasses import dataclass, field
import transformers


@dataclass
class TrainingArguments(transformers.Seq2SeqTrainingArguments):
    """
    Arguments related to the training process, extending Hugging Face's Seq2SeqTrainingArguments
    with custom options for project management, model freezing, and LoRA.
    """
    project_name: str = field(
        default=None,
        metadata={"help": "The name of the project, used for logging and tracking (e.g., with Weights & Biases)."},
    )

    training_stage: str = field(
        default=None,
        metadata={"help": "The training stage, e.g., 'pretrain' for pre-training, 'finetune' for fine-tuning."},
    )


@dataclass
class DatasetArguments:
    """
    Arguments related to data loading and processing.
    """

    train_datasets: List[List[str]] = field(default=None, metadata={"help": "The file path to the training dataset."})
    val_datasets: List[List[str]] = field(default=None, metadata={"help": "The file path to the validation dataset."})


@dataclass
class ModelArguments:
    """
    Arguments related to the model architecture and its core configuration.
    """
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "The base pre-trained model or path to be used as a backbone (e.g., a LLaMA variant)."},
    )

    model_base: Optional[str] = field(
        default=None,
        metadata={"help": "The base pre-trained model or path to be used as a backbone (e.g., a LLaMA variant)."},
    )

    model_type: Optional[str] = field(
        default=None,
        metadata={
            "help": "The type of model architecture to use (e.g., 'llava', 'qwen-vl'). Helps in loading custom code."
        },
    )

    model_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "The specific model checkpoint to load. Can be a local path or a Hugging Face Hub identifier."
        },
    )

    model_max_length: int = field(
        default=4096,
        metadata={"help": "The maximum sequence length (in tokens) for the model's input."},
    )
