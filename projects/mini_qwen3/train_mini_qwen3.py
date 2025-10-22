#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   train_mini_qwen3.py
@Time    :   2025/09/29 19:11:04
@Author  :   Pengcheng Lu 
@Version :   1.0
@Contact :   lupengcheng.1007@bytedance.com
@Desc    :   None
'''
import os
import sys
import argparse
from typing import List, Tuple, Union
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, Trainer, DataCollatorForLanguageModeling
from trl import SFTTrainer, GRPOTrainer
from datasets import load_dataset
from datasets import Dataset as HFDataset
<<<<<<< HEAD
# sys.path.append('/mnt/bn/valley2/lupengcheng.1007/workspace/pyroflux/src')
from pyroflux.utils.arguments import TrainingArguments, DatasetArguments, ModelArguments
from pyroflux.utils import download_from_hf
=======
sys.path.append('/mnt/bn/valley2/lupengcheng.1007/workspace/pyroflux/src')
from pyroflux.utils.arguments import TrainingArguments, DatasetArguments, ModelArguments
from pyroflux.utils import download_from_hf
import wandb

>>>>>>> dev


# wandb.init(project="mini_qwen3")
# os.environ['WANDB_API_KEY'] = "fa29c1cf889886759c4f2845dd337730ee56203e"
DATASET_ROOT = "/root/datasets"
MODEL_ROOT = "/root/models"
CKPT_ROOT = "/root/ckpts"


def load_model(model_args: ModelArguments, use_hf_download: bool = True) -> AutoModelForCausalLM:
    if use_hf_download:
        download_from_hf(model_args.model_name_or_path, repo_type="model", local_root=MODEL_ROOT)
    if not os.path.exists(os.path.join(MODEL_ROOT, model_args.model_name_or_path)):
        os.makedirs(os.path.join(MODEL_ROOT, model_args.model_name_or_path), exist_ok=True)
    local_model_path = os.path.join(MODEL_ROOT, model_args.model_name_or_path)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            local_model_path if use_hf_download else model_args.model_name_or_path,
            dtype=torch.float32,
            local_files_only=True if use_hf_download else False,
            cache_dir=os.path.join(MODEL_ROOT, model_args.model_name_or_path))
    except Exception as e:
        print(f"Failed to load model: {e}")
        model = None
    try:
        processor = AutoProcessor.from_pretrained(
            local_model_path if use_hf_download else model_args.model_name_or_path,
            local_files_only=True if use_hf_download else False,
            cache_dir=os.path.join(MODEL_ROOT, model_args.model_name_or_path))
    except Exception as e:
        print(f"Failed to load processor: {e}")
        processor = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            local_model_path if use_hf_download else model_args.model_name_or_path,
            local_files_only=True if use_hf_download else False,
            cache_dir=os.path.join(MODEL_ROOT, model_args.model_name_or_path))
    except Exception as e:
        print(f"Failed to load tokenizer: {e}")
        tokenizer = None
    return model, processor, tokenizer


class PretrainDataset(Dataset):

    def __init__(self, dataset: HFDataset, processor: AutoProcessor, training_stage: str = "pre"):
        self.dataset = dataset
        self.processor = processor
        self.training_stage = training_stage
        self._process = {
            "pre": self._pre_process,
            "sft": self._sft_process,
            "rl": self._rl_process,
        }

    def __len__(self):
        return self.dataset.__len__()

    def _pre_process(self, example):
        example = self.processor(example["text"])
        return example

    def _sft_process(self, example):
        example = self.processor(example["text"])
        return example

    def _rl_process(self, example):
        example["text"] = self.processor(example["text"])
        return example

    def __getitem__(self, index):
        return self._process[self.training_stage](self.dataset[index])


# def collate_fn(batch):
#     for item in batch:

#         item["input_ids"] = torch.tensor(item["text"])
#     return batch


def load_torch_datasets(dataset_args: List[List[str]],
                        processor: Union[AutoProcessor, AutoTokenizer],
                        training_stage: str = "pre",
                        training_phase: str = 'train',
                        use_hf_download: bool = True) -> Dataset:
    datasets = []
    for dataset in dataset_args:
        repo_id = dataset[0]
        if use_hf_download:
            download_from_hf(repo_id, repo_type="dataset", local_root=DATASET_ROOT)
        else:
            if not os.path.exists(os.path.join(DATASET_ROOT, repo_id)):
                os.makedirs(os.path.join(DATASET_ROOT, repo_id), exist_ok=True)
        local_dataset_path = os.path.join(DATASET_ROOT, repo_id)
        dataset = load_dataset(*dataset, split=training_phase, cache_dir=local_dataset_path)
        dataset = dataset.filter(lambda x: len(x['text'].strip()) > 0)
        dataset = PretrainDataset(dataset, processor, training_stage)
        datasets.append(dataset)
    datasets = ConcatDataset(datasets)
    return datasets


def _load_torch_datasets(dataset_args: DatasetArguments,
                         processor: Union[AutoProcessor, AutoTokenizer],
                         training_stage: str = "pre",
                         use_hf_download: bool = True) -> Tuple[Dataset, Dataset]:
    train_datasets = []
    val_datasets = []
    if dataset_args.train_datasets is not None:
        for dataset in dataset_args.train_datasets:
            repo_id = dataset[0]
            if use_hf_download:
                download_from_hf(repo_id, repo_type="dataset", local_root=DATASET_ROOT)
            else:
                if not os.path.exists(os.path.join(DATASET_ROOT, repo_id)):
                    os.makedirs(os.path.join(DATASET_ROOT, repo_id), exist_ok=True)
            local_dataset_path = os.path.join(DATASET_ROOT, repo_id)
            dataset = load_dataset(*dataset, split="train", cache_dir=local_dataset_path)
            dataset = PretrainDataset(dataset)
            train_datasets.append(dataset)
        train_datasets = ConcatDataset(train_datasets, processor, training_stage)
    if dataset_args.val_datasets is not None:
        for dataset in dataset_args.val_datasets:
            repo_id = dataset[0]
            if use_hf_download:
                download_from_hf(repo_id, repo_type="dataset", local_root=DATASET_ROOT)
            if not os.path.exists(os.path.join(DATASET_ROOT, repo_id)):
                os.makedirs(os.path.join(DATASET_ROOT, repo_id), exist_ok=True)
            local_dataset_path = os.path.join(DATASET_ROOT, repo_id)
            dataset = load_dataset(*dataset, split="validation", cache_dir=local_dataset_path)
            dataset = PretrainDataset(dataset, processor, training_stage)
            val_datasets.append(dataset)
        val_datasets = ConcatDataset(val_datasets)
    return train_datasets, val_datasets


def pretrain(config_path: str):
    parser = transformers.HfArgumentParser((ModelArguments, DatasetArguments, TrainingArguments))
    model_args, dataset_args, training_args = parser.parse_yaml_file(config_path)
    training_args.learning_rate = float(training_args.learning_rate)
    model, processor, tokenizer = load_model(model_args)
    if model is None or (processor is None or tokenizer is None):
        return

    train_datasets = load_torch_datasets(dataset_args.train_datasets, processor if processor is not None else tokenizer,
                                         training_args.training_stage, "train")
    val_datasets = load_torch_datasets(dataset_args.val_datasets, processor if processor is not None else tokenizer,
                                       training_args.training_stage, "validation")
    # train_datasets, val_datasets = _load_torch_datasets(dataset_args, processor if processor is not None else tokenizer, training_args.training_stage)

    if training_args.bf16:
        model.to(torch.bfloat16)
    elif training_args.fp16:
        model.to(torch.float16)

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_datasets,
        eval_dataset=val_datasets,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[])
    trainer.train()
    trainer.save_state()
    trainer.save_model()
    trainer.model.save_pretrained(training_args.output_dir)
    trainer.tokenizer.save_pretrained(training_args.output_dir)
    trainer.processor.save_pretrained(training_args.output_dir)
<<<<<<< HEAD
=======


def sft(config: str):
    parser = transformers.HfArgumentParser((ModelArguments, DatasetArguments, TrainingArguments))
    model_args, dataset_args, training_args = parser.parse_yaml_file(config_path)
    training_args.learning_rate = float(training_args.learning_rate)
    model, processor, tokenizer = load_model(model_args)
    if model is None or (processor is None or tokenizer is None):
        return

    train_datasets = load_torch_datasets(dataset_args.train_datasets, processor if processor is not None else tokenizer,
                                         training_args.training_stage, "train")
    val_datasets = load_torch_datasets(dataset_args.val_datasets, processor if processor is not None else tokenizer,
                                       training_args.training_stage, "validation")
>>>>>>> dev

    
    if training_args.bf16:
        model.to(torch.bfloat16)
    elif training_args.fp16:
        model.to(torch.float16)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_datasets,
        eval_dataset=val_datasets,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[])
    trainer.train()
    trainer.save_state()
    trainer.save_model()
    trainer.model.save_pretrained(training_args.output_dir)
    trainer.tokenizer.save_pretrained(training_args.output_dir)
    # trainer.processor.save_pretrained(training_args.output_dir)


def rl(config: str):
    parser = transformers.HfArgumentParser((ModelArguments, DatasetArguments, TrainingArguments))
    model_args, dataset_args, training_args = parser.parse_yaml_file(config_path)
    training_args.learning_rate = float(training_args.learning_rate)
    model, processor, tokenizer = load_model(model_args)
    if model is None or (processor is None or tokenizer is None):
        return

    train_datasets = load_torch_datasets(dataset_args.train_datasets, processor if processor is not None else tokenizer,
                                         training_args.training_stage, "train")
    val_datasets = load_torch_datasets(dataset_args.val_datasets, processor if processor is not None else tokenizer,
                                       training_args.training_stage, "validation")

    
    if training_args.bf16:
        model.to(torch.bfloat16)
    elif training_args.fp16:
        model.to(torch.float16)

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_datasets,
        eval_dataset=val_datasets,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[])
    trainer.train()
    trainer.save_state()
    trainer.save_model()
    trainer.model.save_pretrained(training_args.output_dir)
    trainer.tokenizer.save_pretrained(training_args.output_dir)
    trainer.processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--train_mode", type=str, default="pretrain", choices=["pre", "sft", "rl"], help="Training mode")
    argparser.add_argument("--config_path", type=str, help="Path to the config file")
    argparser.add_argument("--local_rank", type=int, default=-1, help="Local rank for distributed training")
    args = argparser.parse_args()
    if args.train_mode == "pre":
        pretrain(args.config_path)
    elif args.train_mode == "sft":
        sft(args.config_path)
    elif args.train_mode == "rl":
        rl(args.config_path)
