from datasets import load_dataset

dataset = load_dataset("artefactory/argimi-ardian-finance-10k-text", split="train")
print(dataset[0,1,2,3,4])          # 看第 1 条
print(dataset[1]["text"])  # 只看文本字段
