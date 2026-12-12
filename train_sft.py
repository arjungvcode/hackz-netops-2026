# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers>=4.51", "trl>=0.20", "peft>=0.14", "bitsandbytes", "datasets", "accelerate", "huggingface_hub"]
# ///
"""QLoRA SFT of Qwen3-8B on netops_train.jsonl, then push the merged model.

    hf jobs uv run --flavor a10g-large --timeout 2h --secrets HF_TOKEN train_sft.py
    python train_sft.py --data netops_train.jsonl --merge none     # Colab T4: push the adapter only

Only the assistant's JSON is trained on. 40 rows are held out and scored at the end (valid JSON, exact match).
"""
import argparse
import gc
import json

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

parser = argparse.ArgumentParser()
parser.add_argument("--base", default="Qwen/Qwen3-8B")
parser.add_argument("--data", default="Puffinism/hackz-netops-dataset", help="Hub dataset id or a local .jsonl")
parser.add_argument("--out", default="Puffinism/netops-qwen3-8b")
parser.add_argument("--steps", type=int, default=120)
parser.add_argument("--merge", choices=("cpu", "none"), default="cpu")
args = parser.parse_args()

bf16 = torch.cuda.is_bf16_supported()  # a T4 has no bf16
dtype = torch.bfloat16 if bf16 else torch.float16
tok = AutoTokenizer.from_pretrained(args.base)

raw = load_dataset("json", data_files=args.data, split="train") if args.data.endswith(".jsonl") \
    else load_dataset(args.data, split="train")
split = raw.train_test_split(test_size=40, seed=0)


def to_prompt_completion(row):
    system, user, answer = row["messages"]
    # The prompt ends exactly where inference does: enable_thinking=False leaves an empty think block.
    prompt = tok.apply_chat_template([system, user], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return {"prompt": prompt, "completion": answer["content"] + tok.eos_token}


train = split["train"].map(to_prompt_completion, remove_columns=["messages"])

model = AutoModelForCausalLM.from_pretrained(
    args.base, device_map={"": 0}, torch_dtype=dtype,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
)
trainer = SFTTrainer(
    model=model, processing_class=tok, train_dataset=train,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules="all-linear"),
    args=SFTConfig(
        output_dir="out", max_steps=args.steps, per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=5, max_length=4096,
        gradient_checkpointing=True, bf16=bf16, fp16=not bf16, save_strategy="no", report_to="none",
        completion_only_loss=True,
    ),
)
trainer.train()

# Held-out check, greedy, on the adapter that was just trained.
model = trainer.model.eval()
valid = exact = 0
for row in split["test"]:
    system, user, answer = row["messages"]
    ids = tok.apply_chat_template([system, user], add_generation_prompt=True, enable_thinking=False,
                                  return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=1200, do_sample=False)
    reply = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    try:
        valid += isinstance(json.loads(reply).get("tool_calls"), list)
        exact += json.loads(reply) == json.loads(answer["content"])
    except ValueError:
        pass
print(f"HELD-OUT valid_json={valid}/40 exact_match={exact}/40", flush=True)

if args.merge == "none":
    trainer.model.push_to_hub(args.out + "-lora")
    tok.push_to_hub(args.out + "-lora")
else:  # merging into 4-bit weights loses precision: reload the base in 16-bit and merge there
    adapter = "adapter"
    trainer.model.save_pretrained(adapter)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype, device_map={"": "cpu"})
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.push_to_hub(args.out)
    tok.push_to_hub(args.out)
print("DONE", args.out, flush=True)
