import torch

def print_gpu_info():
    print("\n🚀 正在唤醒服务器显卡阵列...")
    print("-" * 50)
    
    # 检查 PyTorch 是否成功探测到显卡
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"✅ 成功连接！检测到 {gpu_count} 张可用 GPU。")
        
        # 遍历打印每张卡的尊容
        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            # 获取显存（将其从 Byte 转换为 GB）
            total_memory = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
            print(f"   [GPU {i}] 型号: {gpu_name} | 显存: {total_memory:.1f} GB")
    else:
        print("❌ 警告：未检测到 GPU，目前只能使用 CPU 进行计算。")
        
    print("-" * 50)
    print("环境基座测试完毕！\n")

if __name__ == "__main__":
    print_gpu_info()