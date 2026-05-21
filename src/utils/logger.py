import logging
import os
from logging.handlers import RotatingFileHandler

# 【改动点 1】：增加 filename 参数
def setup_logger(name="NexusCore", filename="system.log"):
    """
    初始化全局日志记录器，支持按大小滚动轮转。
    """
    log_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../logs"))
    os.makedirs(log_dir, exist_ok=True)
    
    # 【改动点 2】：根据传入的文件名生成日志文件
    log_file = os.path.join(log_dir, filename)

    logger = logging.getLogger(name)
    
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | [%(filename)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=20 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger

# 默认导出给主网关使用
logger = setup_logger(name="API_Gateway", filename="api.log")