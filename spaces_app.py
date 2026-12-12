"""Free fallback: the fine-tuned model on a Gradio ZeroGPU Space.

Upload as the Space's app.py (Gradio SDK, ZeroGPU hardware; ZeroGPU hosting needs a Hugging Face PRO account):
    hf repos create Puffinism/netops-space --type space --sdk gradio
    hf upload Puffinism/netops-space spaces_app.py app.py --type space
    hf upload Puffinism/netops-space spaces_requirements.txt requirements.txt --type space
Then set HF_ENDPOINT_URL=https://puffinism-netops-space.hf.space. The agent calls the `chat` API below.
"""
import os

MODEL = os.environ.get("MODEL_ID", "Puffinism/netops-qwen3-8b")
_state = {}


def build_prompt(tokenizer, system: str, user: str) -> str:
    """Same prompt shape the model was trained on: no thinking block."""
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def generate(system: str, user: str) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not _state:  # loaded once; ZeroGPU moves it onto the GPU for each call
        _state["tok"] = AutoTokenizer.from_pretrained(MODEL)
        _state["model"] = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
    tok, model = _state["tok"], _state["model"]
    ids = tok(build_prompt(tok, system, user), return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=1200, do_sample=False)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def make_demo(generate_fn=generate):
    import gradio as gr
    import spaces
    gpu = spaces.GPU(duration=60)(generate_fn)
    with gr.Blocks() as demo:
        gr.Markdown("NetOps tool-call model. API: `chat(system, user)`.")
        system, user, reply = gr.Textbox(label="system"), gr.Textbox(label="user"), gr.Textbox(label="reply")
        gr.Button("Run").click(gpu, [system, user], reply, api_name="chat")
    return demo


if __name__ == "__main__":
    make_demo().queue().launch()
