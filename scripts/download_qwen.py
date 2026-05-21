from modelscope import snapshot_download
import os

def download_7b():
    # 动态获取项目根目录 (根据脚本位置推算)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 设定模型最终的存放家目录
    model_dir = os.path.join(project_root, "models", "qwen-7b-chat")
    cache_dir = os.path.join(project_root, "models")
    
    print("="*50)
    print(f"🚀 开始拉取 Qwen2.5-7B-Instruct")
    print(f"📁 目标存储路径: {model_dir}")
    print("⏳ 体积约 15GB，ModelScope 支持断点续传。如果中断，重新运行即可！")
    print("="*50)
    
    # 强制将模型下载到项目内部，绝不污染系统全局 ~/.cache
    snapshot_download(
        'qwen/Qwen2.5-7B-Instruct', 
        cache_dir=cache_dir,
        local_dir=model_dir
    )
    print("\n✅ 恭喜！S3 7B 模型下载完成！完全存放于本地项目结构中。")

if __name__ == "__main__":
    download_7b()

