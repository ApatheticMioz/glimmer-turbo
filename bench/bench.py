#!/usr/bin/env python3
"""Generation speed on fixed public prompts, at the model's recommended sampling (temperature 1, top-p 0.95, top-k 64).
usage: bench.py <label> [--port 8080] [--seeds 3] [--max-tokens 700]     writes results/<label>.json
       bench.py --compare <label> <label> ...                            prints a table
Speeds come from the server's own timings: generated tokens / generation time, prompt reading not included."""
import argparse, json, statistics as st, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "llama.cpp"


def source(path, chars):
    return (SRC / path).read_text()[:chars]


CODE = '''def parse_duration(s):
    total = 0
    num = ""
    for ch in s:
        if ch.isdigit():
            num += ch
        elif ch == "h":
            total += int(num) * 3600; num = ""
        elif ch == "m":
            total += int(num) * 60; num = ""
        elif ch == "s":
            total += int(num); num = ""
    return total

def format_duration(sec):
    h = sec // 3600
    m = sec % 3600 // 60
    s = sec % 60
    return f"{h}h{m}m{s}s"

class Timer:
    def __init__(self, spec):
        self.left = parse_duration(spec)
    def tick(self):
        self.left -= 1
        return self.left > 0
    def __str__(self):
        return format_duration(self.left)
'''
PROMPTS = {
    "write code": "Write a Python class for an LRU cache with a time-to-live per entry, thread safe, with type hints and a few unit tests.",
    "edit code": "Rewrite this file so that invalid input raises ValueError and days ('d') are supported. Return the complete file.\n\n```python\n" + CODE + "```",
    "explain code": "Explain step by step what can go wrong in this code and how you would test it.\n\n```python\n" + CODE + "```",
    "math": "A tank has two inlets that fill it in 6 and 9 hours and a drain that empties it in 12 hours. All open at once, but the drain is closed after 2 hours. When is the tank full? Show the reasoning.",
    "json": "Return only JSON: a list of 12 fictional employees with id, name, role, hire_date, skills (3 each) and address (street, city, zip).",
    "shell": "Write a bash script that backs up a folder with rsync, keeps 7 daily and 4 weekly snapshots using hard links, logs errors, and refuses to run twice at the same time.",
    "prose": "Write a short story about a lighthouse keeper who finds a message that was written in their own handwriting.",
    "advice": "What should I consider when choosing between PostgreSQL and SQLite for a small web app that may grow? Give a recommendation.",
    "long context": lambda: "Here is a source file.\n\n```cpp\n" + source("src/llama-kv-cache.cpp", 90000) + "\n```\n\nDescribe how find_slot chooses cells, then write a short C++ sketch of the same idea.",
}


def ask(port, text, seed, n):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "seed": seed, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(req, timeout=240))["timings"]
    steps = t["predicted_n"] - t.get("draft_n_accepted", 0)
    return {"tokens": t["predicted_n"], "ms": t["predicted_ms"], "steps": steps, "prompt_tokens": t["prompt_n"], "prompt_ms": t["prompt_ms"]}


def speed(rows):
    return 1000 * sum(r["tokens"] for r in rows) / sum(r["ms"] for r in rows)


def compare(labels):
    runs = [json.loads((HERE / "results" / f"{x}.json").read_text()) for x in labels]
    print("| prompt | " + " | ".join(labels) + " |\n|---|" + "---|" * len(runs))
    for name in runs[0]["prompts"]:
        print(f"| {name} | " + " | ".join(f"{speed(r['prompts'][name]):.0f}" for r in runs) + " |")
    every = [[x for rows in r["prompts"].values() for x in rows] for r in runs]
    print("| **all tokens / all time** | " + " | ".join(f"**{speed(e):.0f}**" for e in every) + " |")
    print("| median answer | " + " | ".join(f"{st.median(1000 * x['tokens'] / x['ms'] for x in e):.0f}" for e in every) + " |")
    print("| tokens per step | " + " | ".join(f"{sum(x['tokens'] for x in e) / sum(x['steps'] for x in e):.2f}" for e in every) + " |")
    print("| ms per step | " + " | ".join(f"{sum(x['ms'] for x in e) / sum(x['steps'] for x in e):.1f}" for e in every) + " |")
    print("| reading the long prompt | " + " | ".join(f"{1000 * r['prompts']['long context'][0]['prompt_tokens'] / r['prompts']['long context'][0]['prompt_ms']:.0f}" for r in runs) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label", nargs="+"); ap.add_argument("--compare", action="store_true")
    ap.add_argument("--port", type=int, default=8080); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--max-tokens", type=int, default=700)
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(a.label))
    out = {}
    ask(a.port, "Say hello.", 0, 30)  # warm-up, not counted
    for name, text in PROMPTS.items():
        text = text() if callable(text) else text
        out[name] = [ask(a.port, text, 1 + s, a.max_tokens) for s in range(a.seeds)]
        print(f"{name:14s} {speed(out[name]):6.0f} tok/s", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{a.label[0]}.json").write_text(json.dumps({"seeds": a.seeds, "max_tokens": a.max_tokens, "prompts": out}, indent=1))
    print(f"{'all':14s} {speed([x for r in out.values() for x in r]):6.0f} tok/s")
