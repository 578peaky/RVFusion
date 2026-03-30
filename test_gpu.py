import torch
# import os
# os.environ["CUDA_HOME"] = "/home/lubohan/.local/CUDA12.0.0"
# os.environ["PATH"] = f"/home/lubohan/.local/CUDA12.0.0/bin:{os.environ['PATH']}"
# os.environ["LD_LIBRARY_PATH"] = f"/home/lubohan/.local/CUDA12.0.0/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"

# pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

import torch
print(f"PyTorch版本: {torch.__version__}")          # 应输出 2.1.0+cu121
print(f"CUDA可用: {torch.cuda.is_available()}")     # 应输出 True
print(f"当前GPU: {torch.cuda.get_device_name(0)}")  # 应显示 RTX 3090


# 检查 GPU 是否可用
if torch.cuda.is_available():
    print("GPU 可用")
    print(f"当前 GPU 设备: {torch.cuda.get_device_name(0)}")
    print(f"GPU 设备数量: {torch.cuda.device_count()}")
else:
    print("GPU 不可用，使用 CPU")