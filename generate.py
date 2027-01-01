import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

ROOT = Path(__file__).resolve().parent
MODEL_DIRS = {
    "base": ROOT / "Qwen3-0.6B-Base",
    "full": ROOT / "outputs_full",
    "lora": ROOT / "outputs_lora",
}

MODEL = "full"  # "base", "full" or "lora"
MAX_NEW_TOKENS = 2048
DO_SAMPLE = True
TEMPERATURE = 0.7
TOP_P = 0.95
TOP_K = 20


@torch.inference_mode()
def main():
    model_dir = MODEL_DIRS[MODEL]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    sampling = {}
    if DO_SAMPLE:
        sampling = dict(temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K)

    print(f"Model: {MODEL} | Decoding: {'sampling' if DO_SAMPLE else 'greedy'}")
    print("Each question starts a new conversation. Type 'exit' to quit.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)

        print("Assistant: ", end="", flush=True)
        model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            pad_token_id=tokenizer.pad_token_id,
            streamer=streamer,
            **sampling,
        )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
