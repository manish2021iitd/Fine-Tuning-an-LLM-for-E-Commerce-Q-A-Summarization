import os, json, argparse
from dataclasses import dataclass
from typing import Dict
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def format_example(ex: Dict):
    # Simple Alpaca-style prompt
    inst, inp, out = ex["instruction"], ex.get("input", ""), ex.get("output", "")
    if inp:
        prompt = f"### System\nYou are an e-commerce assistant.\n\n### Instruction\n{inst}\n\n### Input\n{inp}\n\n### Response\n"
    else:
        prompt = f"### System\nYou are an e-commerce assistant.\n\n### Instruction\n{inst}\n\n### Response\n"
    return prompt + out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("BASE_MODEL", "mistralai/Mistral-7B-v0.1"))
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--output_dir", default="checkpoints/ecom-lora")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--no_qlora", dest="qlora", action="store_false")
    ap.set_defaults(qlora=True)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_len", type=int, default=1024)
    args = ap.parse_args()

    train_path = os.path.join(args.data_dir, "train.jsonl")
    val_path = os.path.join(args.data_dir, "val.jsonl")

    dataset = load_dataset("json", data_files={"train": train_path, "validation": val_path})

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tok_fn(ex):
        text = format_example(ex)
        toks = tokenizer(text, truncation=True, max_length=args.max_len)
        toks["labels"] = toks["input_ids"].copy()
        return toks

    tokenized = dataset.map(tok_fn, remove_columns=dataset["train"].column_names)

    if args.qlora:
        import bitsandbytes as bnb  # noqa
        model = AutoModelForCausalLM.from_pretrained(
            args.model, load_in_4bit=True, device_map="auto"
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto")

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"]
    )
    model = get_peft_model(model, lora)

    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=50,
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=200,
        save_total_limit=2,
        bf16=True,
        report_to=["none"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.03
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
