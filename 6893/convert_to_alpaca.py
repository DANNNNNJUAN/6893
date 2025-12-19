#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
convert_to_alpaca.py

从本地缓存（hf_datasets_cache 里的 Arrow 文件）重新加载
oieieio/Finance-Instruct-500k，然后转成 LLaMA-Factory 需要的 Alpaca 格式。

字段映射：
  system   -> system
  user     -> instruction
  assistant-> output
  input    -> 统一设为 ""
  history  -> []

默认输出：
  如果存在 LLaMA-Factory/data/ 目录：
      LLaMA-Factory/data/finance_instruct_500k_alpaca.json
  否则：
      DATA/finance_instruct_500k_alpaca.json
"""

import os
import json
import argparse
from datasets import load_dataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_id",
        type=str,
        default="oieieio/Finance-Instruct-500k",
        help="HuggingFace 数据集 ID（默认 oieieio/Finance-Instruct-500k）",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="要使用的 split（默认 train）",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="/burg/stats/users/kj2712/6893/hf_datasets_cache",
        help="HF 数据缓存目录（必须指向你已有 Arrow 缓存的目录）",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="输出 Alpaca JSON 路径（可选）",
    )
    return parser.parse_args()


def sample_to_alpaca(example: dict):
    """
    将一条 {system, user, assistant} 转成 Alpaca 格式。
    缺 user / assistant 的样本直接丢弃。
    """
    system = (example.get("system") or "").strip()
    user = (example.get("user") or "").strip()
    assistant = (example.get("assistant") or "").strip()

    if not user or not assistant:
        return None

    ex = {
        "instruction": user,
        "input": "",
        "output": assistant,
        "system": system,
        "history": [],  # 单轮 QA
    }
    return ex


def main():
    args = parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))

    # DATA 目录备用
    data_dir = os.path.join(project_root, "DATA")
    os.makedirs(data_dir, exist_ok=True)

    # 默认输出路径逻辑
    llama_data_dir = os.path.join(project_root, "LLaMA-Factory", "data")
    if args.output_json is not None:
        output_json = args.output_json
        os.makedirs(os.path.dirname(output_json), exist_ok=True)
    elif os.path.isdir(llama_data_dir):
        os.makedirs(llama_data_dir, exist_ok=True)
        output_json = os.path.join(
            llama_data_dir, "finance_instruct_500k_alpaca.json"
        )
    else:
        output_json = os.path.join(
            data_dir, "finance_instruct_500k_alpaca.json"
        )

    print(f"📂 使用缓存目录：{args.cache_dir}")
    print(f"📥 从数据集 {args.dataset_id} ({args.split}) 重新加载（会直接用 Arrow 缓存）...")
    ds = load_dataset(
        args.dataset_id,
        split=args.split,
        cache_dir=args.cache_dir,
    )
    print(f"✅ 加载成功，样本数：{len(ds)}")

    print(f"💾 输出 Alpaca JSON：{output_json}")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    kept, skipped = 0, 0

    print("🔄 正在流式写入（避免一次性占大内存）...")

    with open(output_json, "w", encoding="utf-8") as f:
        f.write("[\n")
        first = True
        for ex in ds:
            alpaca_ex = sample_to_alpaca(ex)
            if alpaca_ex is None:
                skipped += 1
                continue

            if not first:
                f.write(",\n")
            json.dump(alpaca_ex, f, ensure_ascii=False)
            first = False
            kept += 1
        f.write("\n]\n")

    print("🎉 转换完成！")
    print(f"✅ 保留样本数：{kept}")
    print(f"⚠️ 丢弃样本数（缺 user/assistant）：{skipped}")
    print(f"📁 最终文件：{output_json}")


if __name__ == "__main__":
    main()
