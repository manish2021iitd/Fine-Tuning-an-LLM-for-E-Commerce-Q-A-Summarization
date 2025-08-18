import argparse, json, os, random
from pathlib import Path

SYS_PROMPT = (
    "You are an e-commerce assistant. Be concise, factual, and avoid hallucinations."
)

TEMPLATES = {
    "summarize": "Summarize the customer review in one sentence.",
    "qa": "Answer the product question using the given facts.",
    "compare": "Compare the two products and recommend one with justification."
}


def to_record(task: str, inp: str, out: str):
    return {"instruction": TEMPLATES[task], "input": inp, "output": out}


def main(raw_dir: str, out_dir: str, split=(0.9, 0.05, 0.05), seed: int = 42):
    random.seed(seed)
    raw = Path(raw_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Expect input files you assembled: reviews.jsonl, qa.jsonl, compare.jsonl
    pool = []
    for fname, task in [("reviews.jsonl", "summarize"), ("qa.jsonl", "qa"), ("compare.jsonl", "compare")]:
        fpath = raw / fname
        if not fpath.exists():
            continue
        with fpath.open() as f:
            for line in f:
                obj = json.loads(line)
                pool.append(to_record(task, obj.get("input", obj.get("text", "")), obj.get("output", obj.get("label", ""))))

    random.shuffle(pool)
    n = len(pool)
    n_train = int(split[0]*n)
    n_val = int(split[1]*n)

    files = {
        "train.jsonl": pool[:n_train],
        "val.jsonl": pool[n_train:n_train+n_val],
        "test.jsonl": pool[n_train+n_val:]
    }
    for name, data in files.items():
        with (out / name).open("w") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print({k: len(v) for k, v in files.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    main(args.raw_dir, args.out_dir)
