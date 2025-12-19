from huggingface_hub import snapshot_download

local_dir = "/burg/stats/users/kj2712/6893/Qwen2.5-7B-Instruct"

snapshot_download(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    local_dir=local_dir,
    local_dir_use_symlinks=False,  # 全部下载成真实文件，不用软链接，适合集群文件系统
)

print("✅ 模型已下载到：", local_dir)
