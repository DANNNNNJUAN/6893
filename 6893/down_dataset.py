#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
down_dataset.py

功能：
  - 从 HuggingFace 下载 oieieio/Finance-Instruct-500k 数据集
  - 使用你指定的缓存目录：/burg/stats/users/kj2712/6893/hf_datasets_cache
  - 把 train split 保存为 JSONL：DATA/finance_instruct_500k_raw.jsonl

运行方式（在项目根目录执行）：
  python down_dataset.py
"""

import os
from datasets import load_dataset

def main():
    # 项目根目录（脚本所在目录）
    project_root = os.path.dirname(os.path.abspath(__file__))

    # 1. 缓存目录（你已经验证过这个路径可以下载）
    cache_dir = "/burg/stats/users/kj2712/6893/hf_datasets_cache"
    os.makedirs(cache_dir, exist_ok=True)

    # 2. 数据目录，统一用你喜欢的 DATA/ 前缀
    data_dir = os.path.join(project_root, "DATA")
    os.makedirs(data_dir, exist_ok=True)

    output_jsonl = os.path.join(data_dir, "finance_instruct_500k_raw.jsonl")

    print("📥 正在从 HuggingFace 下载数据集：oieieio/Finance-Instruct-500k")
    print(f"🗂 HF 缓存目录：{cache_dir}")
    print(f"💾 输出 JSONL 路径：{output_jsonl}")

    # 3. 下载数据集（你已验证这段能跑）
    ds = load_dataset(
        "oieieio/Finance-Instruct-500k",
        cache_dir=cache_dir,
    )

    # Data structure: 通常只有一个 'train' split
    print("✅ 数据集加载完成：", ds)
    train_ds = ds["train"]
    print(f"🔢 train 样本数：{len(train_ds)}")

    # 4. 保存成 JSONL（每行一条样本）
    print("🔄 正在写入 JSONL（可能需要一点时间）...")
    train_ds.to_json(output_jsonl)

    print("🎉 完成！")
    print(f"原始数据已保存到：{output_jsonl}")


if __name__ == "__main__":
    main()
