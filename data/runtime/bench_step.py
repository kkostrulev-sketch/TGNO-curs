import os, sys, time, json, torch
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from inference.app.prompts import target_prefix, expected_completion

base = r"C:\Users\kkost\models\Qwen3-0.6B-Base"
use_gc = sys.argv[1] == "gc"
b = int(sys.argv[2])
seq = int(sys.argv[3]) if len(sys.argv) > 3 else 768
tok = AutoTokenizer.from_pretrained(base)
tok.pad_token = tok.eos_token
tok.padding_side = "right"
rows = [json.loads(l) for l in open("data/train.jsonl", encoding="utf-8")][:b]
texts = [target_prefix(r["text"]) + expected_completion(r["label"]) for r in rows]
print("token lens", [len(tok(t)["input_ids"]) for t in texts], flush=True)
enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=seq)
ids = enc["input_ids"].cuda(); mask = enc["attention_mask"].cuda(); labels = ids.clone()
print("shape", tuple(ids.shape), flush=True)
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
t0 = time.perf_counter()
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32, attn_implementation="sdpa").cuda()
if use_gc:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, cfg)
model.train(); model.config.use_cache = False
print("load+wrap", round(time.perf_counter() - t0, 2), "reserved MiB", round(torch.cuda.memory_reserved() / 2**20), flush=True)
torch.cuda.reset_peak_memory_stats()
times = []
for k in range(3):
    t = time.perf_counter()
    out = model(input_ids=ids, attention_mask=mask, labels=labels)
    out.loss.backward()
    torch.cuda.synchronize()
    times.append(round(time.perf_counter() - t, 2))
    print("iter", k, times[-1], "loss", round(float(out.loss.detach()), 3), "alloc MiB", round(torch.cuda.memory_allocated() / 2**20), "reserved MiB", round(torch.cuda.memory_reserved() / 2**20), flush=True)
    model.zero_grad(set_to_none=True)
    del out
print("RESULT gc=", use_gc, "b=", b, "seq=", seq, "times=", times, "peak_alloc_MiB=", round(torch.cuda.max_memory_allocated() / 2**20), flush=True)
