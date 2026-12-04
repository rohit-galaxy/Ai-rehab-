"""QLoRA fine-tune of a small instruct model (run on a Colab/Kaggle T4; needs requirements-llm.txt).

    python -m ml.llm.train_qlora --base unsloth/Qwen2.5-3B-Instruct --data ml/data/sft --out ml/artifacts/llm
Exports a LoRA adapter and a Q4_K_M GGUF to serve with Ollama (see ml/llm/Modelfile).
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="unsloth/Qwen2.5-3B-Instruct")
    ap.add_argument("--data", default="ml/data/sft")
    ap.add_argument("--out", default="ml/artifacts/llm")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=16)
    a = ap.parse_args()

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, tok = FastLanguageModel.from_pretrained(a.base, max_seq_length=a.max_seq, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    ds = load_dataset("json", data_files={"train": f"{a.data}/train.jsonl", "validation": f"{a.data}/val.jsonl"})
    ds = ds.map(lambda r: {"text": tok.apply_chat_template(r["messages"], tokenize=False)})
    trainer = SFTTrainer(
        model=model, tokenizer=tok, train_dataset=ds["train"], eval_dataset=ds["validation"],
        args=SFTConfig(output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=4, gradient_accumulation_steps=4,
                       learning_rate=2e-4, warmup_ratio=0.03, lr_scheduler_type="cosine", logging_steps=10, eval_strategy="epoch",
                       dataset_text_field="text", max_seq_length=a.max_seq, bf16=False, fp16=True, report_to="none"),
    )
    trainer.train()
    model.save_pretrained(f"{a.out}/adapter")
    model.save_pretrained_gguf(f"{a.out}/gguf", tok, quantization_method="q4_k_m")
    print(f"adapter + GGUF written to {a.out}")


if __name__ == "__main__":
    main()
