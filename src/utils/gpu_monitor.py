import torch
import gc
from src.utils.logger import logger

class VRAMMonitor:
    @staticmethod
    def check_and_clean(threshold_mb: int = 28000) -> bool:
        """
        检查双卡的显存占用。如果超过警戒水位，则强制执行垃圾回收和显存释放。
        返回 True 表示执行了清理操作。
        """
        if not torch.cuda.is_available():
            return False

        cleaned = False
        device_count = torch.cuda.device_count()

        for i in range(device_count):
            # 获取当前分配的显存 (转换为 MB)
            allocated_mb = torch.cuda.memory_allocated(i) / (1024 * 1024)
            
            if allocated_mb > threshold_mb:
                logger.warning(f"⚠️ GPU-{i} 显存告急! 已占用 {allocated_mb:.1f} MB (阈值: {threshold_mb} MB). 触发紧急回收...")
                cleaned = True

        if cleaned:
            # 1. 强制 Python 释放不再引用的对象
            gc.collect()
            # 2. 强制 PyTorch 释放缓存的显存分配器碎片
            torch.cuda.empty_cache()
            
            # 清理后复查
            for i in range(device_count):
                post_mb = torch.cuda.memory_allocated(i) / (1024 * 1024)
                logger.info(f"✅ GPU-{i} 回收后显存水位: {post_mb:.1f} MB")
                
        return cleaned

    @staticmethod
    def print_current_status():
        """打印当前物理双卡的实时数据"""
        if not torch.cuda.is_available():
            logger.error("CUDA 不可用。")
            return
            
        logger.info("=== 当前 V100 显存状态 ===")
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / (1024**2)
            reserved = torch.cuda.memory_reserved(i) / (1024**2)
            logger.info(f"GPU-{i}: Allocated = {allocated:.1f} MB, Reserved = {reserved:.1f} MB")
        logger.info("==========================")