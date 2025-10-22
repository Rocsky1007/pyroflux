#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   logger.py
@Time    :   2025/09/29 14:36:22
@Author  :   Pengcheng Lu 
@Version :   1.0
@Contact :   lupengcheng.1007@bytedance.com
@Desc    :   None
'''
import sys
import logging


def get_logger(name: str) -> logging.Logger:
    """
    Configures and returns a standard console logger.

    Args:
        name (str): The name of the logger.

    Returns:
        logging.Logger: The configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid adding handlers if they already exist (e.g., in interactive sessions)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = get_logger("main")
