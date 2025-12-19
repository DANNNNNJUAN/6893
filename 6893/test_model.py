from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_dir = "/burg/stats/users/kj2712/6893/Qwen2.5-7B-Instruct"

print("🔍 尝试从本地目录加载 tokenizer 和 model...")

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=torch.float16,  # 有 GPU 的话一般没问题；如果报错再改成 torch.float32
    device_map="auto",
)

print("✅ 模型加载成功，开始生成...")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "用一句话介绍一下你自己。"}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False
    )

reply = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print("🤖 模型回答：", reply)
