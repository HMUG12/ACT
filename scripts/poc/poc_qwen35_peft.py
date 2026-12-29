import os
os.environ["USE_HUB_KERNELS"] = "NO"
import torch, time
from peft import LoraConfig, get_peft_model
from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
from collections import Counter

P = "/root/rivermind-data/poc/qwen3.5-9b"
processor = AutoProcessor.from_pretrained(P)
model = Qwen3_5ForConditionalGeneration.from_pretrained(P, device_map="cuda", dtype=torch.bfloat16)

sfx = Counter()
for n, m in model.named_modules():
    if isinstance(m, torch.nn.Linear):
        sfx[n.rsplit(".", 1)[-1]] += 1
print("linear_suffixes", dict(sfx))

targets = [k for k in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                        "in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z", "out_proj",
                        "linear_q", "linear_k", "val_proj1", "val_proj2", "linear_fc1", "linear_fc2"] if k in sfx]
print("targets", targets)

cfg = LoraConfig(r=16, lora_alpha=32, target_modules=targets, task_type="CAUSAL_LM", bias="none")
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
model.train()

conv = [{"role": "user", "content": [{"type": "text", "text": "用一句话介绍你自己。"}]}]
prompt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
inputs = processor(text=prompt, return_tensors="pt")
inputs = {k: v.to("cuda") for k, v in inputs.items()}
labels = inputs["input_ids"].clone()
t0 = time.time()
out = model(**inputs, labels=labels)
print("loss", float(out.loss.detach()))
out.loss.backward()
gn = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
print("grad_l1", round(gn, 4))
print("step_ok", round(time.time() - t0, 1), "s")
print("vram_peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
