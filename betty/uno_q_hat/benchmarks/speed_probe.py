"""Diagnose llama.cpp speed on the Uno Q: CPU features, threads, grammar cost."""
import os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import llama_cpp
from llama_cpp import Llama, LlamaGrammar
import config, llm_engine

print("cpus visible:", os.cpu_count(), "affinity:", len(os.sched_getaffinity(0)))
print(llama_cpp.llama_print_system_info().decode())
model = config.MODEL_DIR / (sys.argv[1] if len(sys.argv) > 1 else "Llama-3.2-1B-Instruct-Q4_K_M.gguf")
text = llm_engine.SYSTEM_PROMPT[:600]
for th in (1, 2, 4):
    llm = Llama(model_path=str(model), n_ctx=1024, n_threads=th, n_batch=256, verbose=False)
    toks = llm.tokenize(text.encode())
    t0 = time.time(); llm.eval(toks); pe = len(toks) / (time.time() - t0)
    t0 = time.time(); out = llm.create_completion("Count: 1, 2, 3,", max_tokens=20, temperature=0)
    n = out["usage"]["completion_tokens"]; g = n / (time.time() - t0)
    print(f"threads={th}: prompt {pe:.1f} tok/s, gen (no grammar) {g:.2f} tok/s")
    del llm
llm = Llama(model_path=str(model), n_ctx=1024, n_threads=4, n_batch=256, verbose=False)
gr = LlamaGrammar.from_string(llm_engine.GRAMMAR, verbose=False)
simple = LlamaGrammar.from_string('root ::= "{\\"a\\": \\"" [a-z ]* "\\"}"', verbose=False)
for name, g in (("full grammar", gr), ("tiny grammar", simple)):
    t0 = time.time(); out = llm.create_completion("JSON:", max_tokens=20, temperature=0, grammar=g)
    n = out["usage"]["completion_tokens"]; print(f"{name}: {n / (time.time() - t0):.2f} tok/s")
