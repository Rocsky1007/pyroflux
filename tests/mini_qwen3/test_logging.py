#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   test_logging.py
@Time    :   2025/09/30 23:24:27
@Author  :   Pengcheng Lu 
@Version :   1.0
@Contact :   lupengcheng.1007@bytedance.com
@Desc    :   None
'''
import logging
from logging.handlers import RotatingFileHandler

custom_logger = logging.getLogger("my_module")


def configure_global_logging(log_file="all_logs.log", level=logging.INFO, max_bytes=10 * 1024 * 1024, backup_count=5):
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    file_handler = RotatingFileHandler(log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")

    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)


configure_global_logging(log_file="app.log", level=logging.DEBUG)

if __name__ == "__main__":
    logging.debug("根日志器的调试信息")
    logging.info("根日志器的正常信息")

    custom_logger = logging.getLogger("my_module")
    custom_logger.warning("自定义日志器的警告")
    custom_logger.error("自定义日志器的错误")

    try:
        import requests
        requests_logger = logging.getLogger("requests")
        requests_logger.info("requests 库的日志")
    except ImportError:
        pass
