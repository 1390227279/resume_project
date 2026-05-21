import os
import sys

try:
    from modelscope.hub.snapshot_download import snapshot_download
except ImportError:
    print("未找到 modelscope 库。请先执行: pip install modelscope")
    sys.exit(1)

def download_bge_model():
    """
    极速下载 BGE 向量模型到本地 models/ 目录 (使用 ModelScope 国内节点)
    """
    # 在 ModelScope 上的模型 ID
    model_id = "AI-ModelScope/bge-small-zh-v1.5"
    local_dir = "models/bge-small-zh-v1.5"
    
    print("="*50)
    print(f"🚀 开始下载模型: {model_id}")
    print(f"📂 目标本地路径: /root/resume-project/{local_dir}")
    print("⚡ 已切换至 ModelScope (魔搭社区) 极速专线")
    print("="*50)
    
    try:
        # 使用 modelscope 下载整个模型快照
        model_dir = snapshot_download(
            model_id,
            local_dir=local_dir,
            revision='master' # 指定主分支
        )
        print(f"\n✅ 模型已成功下载并落盘至 {model_dir}！")
        print("🔐 【合规检查】完全私有化准备就绪，后续断网即可运行。")
    except Exception as e:
        print(f"\n❌ 下载失败，错误信息: {e}") .

if __name__ == "__main__":
    # 确保 models 目录存在
    os.makedirs("models", exist_ok=True)
    download_bge_model()