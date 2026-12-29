import torch, time
from peft import LoraConfig, get_peft_model
from transformers import Zaya1VLForConditionalGeneration, Zaya1VLProcessor

P = "/root/rivermind-data/poc/zaya1-vl-8b"
processor = Zaya1VLProcessor.from_pretrained(P, temporal_patch_size=1)
model = Zaya1VLForConditionalGeneration.from_pretrained(P, device_map="cuda", torch_dtype=torch.bfloat16)

# list candidate linear module name suffixes
from collections import Counter
sfx = Counter()
for n, m in model.named_modules():
    if isinstance(m, torch.nn.Linear):
        sfx[n.rsplit(".", 1)[-1]] += 1
print("linear_suffixes", dict(sfx))

targets = [k for k in ["linear_q", "linear_k", "val_proj1", "val_proj2", "o_proj", "linear_fc1", "linear_fc2"] if k in sfx]
print("targets", targets)

cfg = LoraConfig(r=16, lora_alpha=32, target_modules=targets, task_type="CAUSAL_LM", bias="none")
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
model.train()

# one synthetic forward/backward step (text-only input)
conv = [{"role": "user", "content": [{"type": "text", "text": "用一句话介绍你自己。"}]}]
prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
inputs = processor(text=prompt, add_special_tokens=True, return_tensors="pt")
inputs = {k: v.to("cuda") for k, v in inputs.items()}
# build labels: text input only, ignore nothing special; use simple next-token target on the same seq
labels = inputs["input_ids"].clone()
t0 = time.time()
out = model(**inputs, labels=labels)
loss = out.loss
print("loss", float(loss))
loss.backward()
gn = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
print("grad_l1", round(gn, 4))
print("step_ok", round(time.time() - t0, 1), "s")
print("vram_peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
