#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   hf_download.py
@Time    :   2025/09/28 15:49:54
@Author  :   Pengcheng Lu 
@Version :   1.0
@Contact :   lupengcheng.1007@bytedance.com
@Desc    :   None
'''
import os
import argparse
from huggingface_hub import snapshot_download
from .configs import config as cfg


def download_from_hf(repo_id: str,
                     repo_type: str = "dataset",
                     local_root: str = None,
                     force_download: bool = False,
                     resume_download: bool = True):
    """
    Downloads a repository from Hugging Face Hub to a local directory.
    Args:
        repo_id (str): The identifier of the Hugging Face repository to download.
        repo_type (str, optional): The type of repository ('dataset', 'model', etc.). Defaults to "dataset".
        local_root (str, optional): The root directory where the repository will be saved. Defaults to "./data".
        force_download (bool, optional): If True, forces re-download even if the repository already exists locally. Defaults to False.
    Returns:
        None
    Notes:
        - If the repository already exists locally and `force_download` is False, the download is skipped.
        - If `force_download` is True, the repository will be re-downloaded and overwrite the existing local copy.
    """
    if local_root is None:
        if repo_type == "dataset":
            local_root = cfg.get("DATASET_ROOT", "./datasets")
        elif repo_type == "model":
            local_root = cfg.get("MODEL_ROOT", "./models")
        else:
            raise ValueError(f"Unsupported repo_type: {repo_type}. Supported types are 'dataset' and 'model'.")
    local_dir = os.path.join(local_root, repo_id)
    if not os.path.exists(local_dir):
        os.makedirs(local_dir, exist_ok=True)
    else:
        if not force_download:
            print(
                f"Repo '{repo_id}' already exists in '{local_dir}'. Skipping download. If you want to re-download, set force_download=True."
            )
            return
        else:
            print(f"Repo '{repo_id}' already exists in '{local_dir}'. Re-downloading as force_download=True.")
    snapshot_download(repo_id=repo_id, repo_type=repo_type, local_dir=local_dir, force_download=force_download, resume_download=resume_download)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", type=str, required=True, help="Hugging Face repo ID")
    parser.add_argument("--repo_type", type=str, default="dataset", help="Type of the repo: model, dataset, or space")
    parser.add_argument("--local_root", type=str, default=None, help="Local root to save the downloaded repo")
    parser.add_argument("--force_download", action="store_true", help="Force download even if the repo already exists")
    parser.add_argument("--resume_download", action="store_true", help="Resume download if the download is interrupted")
    args = parser.parse_args()
    download_from_hf(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        local_root=args.local_root,
        force_download=args.force_download,
        resume_download=args.resume_download)
    print(f"Downloaded {args.repo_type} '{args.repo_id}' to '{os.path.join(args.local_root, args.repo_id)}'")


if __name__ == "__main__":
    main()
