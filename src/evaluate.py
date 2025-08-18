import argparse, json
from datasets import load_dataset
import evaluate as ev
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

rouge = ev.load("rouge")
bleu = ev.load("sacrebleu")


def generate(model, tok, prompt, max_new_tokens=256):
    ids = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens)
    return tok.decode(out[0], skip_special_tokens=True)


def fmt(ex):
    instr, inp = ex["instruction"], ex.get("input", "")
    if inp:
        return f"### System\nYou are an e-commerce assistant.\n\n### Instruction\n{instr}\n\n### Input\n{inp}\n\n### Response\n"
    return f"### System\nYou are an e-commerce assistant.\n\n### Instruction\n{instr}\n\n### Response\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_file", default="data/processed/test.jsonl")
    args = ap.parse_args()

    ds = load_dataset("json", data_files={"test": args.data_file})["test"]
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, device_map="auto")

    preds, refs = [], []
    for ex in ds:
        prompt = fmt(ex)
        out = generate(model, tok, prompt)
        # extract after last '### Response' if needed
        preds.append(out.split("### Response")[-1].strip())
        refs.append(ex.get("output", "").strip())

    r = rouge.compute(predictions=preds, references=refs)
    b = bleu.compute(predictions=preds, references=[[r] for r in refs])

    print({"rougeL": r.get("rougeL"), "bleu": b["score"]})


if __name__ == "__main__":
    main()
