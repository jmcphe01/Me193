"""Stage 2: benchmark GGUF models on the Uno Q (writeup deliverable).

Run ON THE BOARD, inside Betty's container, while Betty uses the rules planner
(so two models are never in RAM at once):

    python3 tools/deploy.py --cmd "docker exec betty-main-1 /app/.cache/.venv/bin/python /app/benchmarks/benchmark_models.py"

Each model runs in its own subprocess so peak RAM is measured cleanly. For each:
peak RSS (MB), cold load time (s), prompt eval speed (tok/s), generation speed
(tok/s), latency per command, and JSON/skill accuracy on the 15 prompts in
prompts.py. Writes benchmarks/results.md and results.json.
"""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))

import config                     # noqa: E402
from prompts import CASES, score  # noqa: E402

MODELS = [
    ("Qwen2.5-1.5B-Instruct Q4_K_M", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    ("Qwen2.5-1.5B-Instruct Q4_0", "qwen2.5-1.5b-instruct-q4_0.gguf"),
    ("Llama-3.2-1B-Instruct Q4_K_M", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
    ("SmolLM2-1.7B-Instruct Q4_K_M", "SmolLM2-1.7B-Instruct-Q4_K_M.gguf"),
    ("Qwen2.5-0.5B-Instruct Q4_K_M", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
]


def bench_one(filename):
    """Runs in a child process. Prints one JSON line with the results."""
    from llm_engine import LlmPlanner, LlmTimeout, to_plan
    from skills import PlanError, validate_plan
    import guard

    path = config.MODEL_DIR / filename
    planner = LlmPlanner(path)
    llm = planner.llm

    # Prompt eval speed: time a fresh evaluation of the full system+user prompt.
    prompt = llm.tokenize(planner_messages_text().encode(), add_bos=True)
    llm.reset()
    t0 = time.time()
    llm.eval(prompt)
    prompt_tok_s = len(prompt) / (time.time() - t0)
    llm.reset()
    t0 = time.time()
    planner.warmup()                 # caches the system prompt, as Betty does at boot
    warmup_s = time.time() - t0

    rows, gen_speeds, latencies, ok_json, correct, in_budget, guarded_ok = [], [], [], 0, 0, 0, 0
    for case in CASES:
        # No llm.reset(): the shared system-prompt prefix stays cached, as in real use.
        try:
            text, stats = planner.raw(case["cmd"], timeout=60)
            actions = validate_plan(to_plan(json.loads(text)))
            ok_json += 1
            good = score(actions, case)
            correct += good
            in_budget += good and stats["total_s"] <= config.LLM_TIMEOUT_S
            g_plan = guard.precheck(case["cmd"]) or guard.ground(case["cmd"], to_plan(json.loads(text)))
            g_good = score(validate_plan(g_plan), case)
            guarded_ok += g_good
            latencies.append(stats["total_s"])
            if stats["gen_tok_s"]:
                gen_speeds.append(stats["gen_tok_s"])
            rows.append({"cmd": case["cmd"], "ok": good, "guarded_ok": g_good,
                         "s": stats["total_s"], "raw": text,
                         "plan": [a["skill"] for a in actions],
                         "said": [a["args"] for a in actions if a["args"]]})
        except (LlmTimeout, json.JSONDecodeError, PlanError) as e:
            rows.append({"cmd": case["cmd"], "ok": False, "error": str(e)[:80]})

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print("RESULT " + json.dumps({
        "file": filename,
        "size_mb": round(path.stat().st_size / 1e6),
        "peak_rss_mb": round(peak_mb),
        "load_s": round(planner.load_s, 2),
        "warmup_s": round(warmup_s, 1),
        "in_budget": in_budget,
        "prompt_tok_s": round(prompt_tok_s, 1),
        "prompt_tokens": len(prompt),
        "gen_tok_s": round(sum(gen_speeds) / len(gen_speeds), 2) if gen_speeds else None,
        "median_latency_s": sorted(latencies)[len(latencies) // 2] if latencies else None,
        "max_latency_s": max(latencies) if latencies else None,
        "valid_json": ok_json,
        "correct": correct,
        "guarded_correct": guarded_ok,
        "n": len(CASES),
        "rows": rows,
    }), flush=True)


def planner_messages_text():
    from llm_engine import SYSTEM_PROMPT
    return SYSTEM_PROMPT + "\nCommand: Type \"Hi\" on the LED matrix"


def main():
    only = sys.argv[1:]
    results = []
    for label, filename in MODELS:
        if only and filename not in only:
            continue
        if not (config.MODEL_DIR / filename).exists():
            print(f"skip {label}: {filename} not in {config.MODEL_DIR}")
            continue
        print(f"\n=== {label} ===", flush=True)
        p = subprocess.run([sys.executable, __file__, "--child", filename],
                           capture_output=True, text=True, timeout=1800)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if not line:
            print("FAILED:", p.stderr[-800:])
            continue
        r = json.loads(line[7:])
        r["label"] = label
        results.append(r)
        print(f"{r['correct']}/{r['n']} correct raw, {r['guarded_correct']}/{r['n']} with guard "
              f"({r['in_budget']} raw-correct within 15 s), {r['valid_json']}/{r['n']} valid, "
              f"load {r['load_s']}s, peak {r['peak_rss_mb']} MB, "
              f"prompt {r['prompt_tok_s']} tok/s, gen {r['gen_tok_s']} tok/s, "
              f"warmup {r['warmup_s']}s, median {r['median_latency_s']}s")
        for row in r["rows"]:
            mark = ("ok " if row["ok"] else "BAD") + ("+G" if row.get("guarded_ok") else "  ")
            print(f"  {mark} {row.get('s', '-')!s:>5}s  {row['cmd'][:50]:50s} "
                  f"{row.get('raw', row.get('error'))}")

    (HERE / "results.json").write_text(json.dumps(results, indent=1))
    write_markdown(results)
    print(f"\nWrote {HERE / 'results.md'}")


def write_markdown(results):
    lines = [
        "# Betty: on-device model benchmark (Arduino Uno Q, 4 GB)",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `benchmark_models.py`. "
        f"llama-cpp-python, CPU only, {config.N_THREADS} threads, n_ctx={config.N_CTX}, "
        "GBNF grammar on. Accuracy = right skills in the right order with the right "
        f"quoted text, over {len(results[0]['rows']) if results else 15} prompts "
        "(single-step, multi-step, IMU and out-of-domain refusals).",
        "",
        "| Model | File MB | Peak RAM MB | Cold load s | Warm-up s | Prompt tok/s | Gen tok/s | Median latency s | Max latency s | Valid JSON | Accuracy (raw model) | Accuracy (with guard) | Raw-correct within 15 s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['label']} | {r['size_mb']} | {r['peak_rss_mb']} | {r['load_s']} | {r['warmup_s']} | "
            f"{r['prompt_tok_s']} | {r['gen_tok_s']} | {r['median_latency_s']} | "
            f"{r['max_latency_s']} | {r['valid_json']}/{r['n']} | "
            f"{r['correct']}/{r['n']} ({100 * r['correct'] // r['n']}%) | "
            f"{r['guarded_correct']}/{r['n']} ({100 * r['guarded_correct'] // r['n']}%) | {r['in_budget']}/{r['n']} |")
    for r in results:
        lines += ["", f"## {r['label']}: per prompt", "",
                  "| Raw | Guard | s | Command | Model output |", "|---|---|---|---|---|"]
        for row in r["rows"]:
            plan = "`" + row["raw"].replace("|", "/") + "`" if "raw" in row else row.get("error", "")
            lines.append(f"| {'✅' if row['ok'] else '❌'} | {'✅' if row.get('guarded_ok') else '❌'} | {row.get('s', '-')} | "
                         f"{row['cmd'].replace('|', '/')} | {plan} |")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        bench_one(sys.argv[2])
    else:
        main()
