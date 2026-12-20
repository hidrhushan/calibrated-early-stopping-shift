# Reasoning-trace generator for Title 5 (shared-budget test-time compute).
# One long sampled trace set per question (n samples), plus forced-answer probes
# on sample 0 at fixed thinking-token checkpoints. Resumable; writes JSONL.
import os, sys, json, time, random, argparse
import pandas as pd
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--deadline", type=float, required=True)  # unix time to stop launching chunks
    ap.add_argument("--limit", type=int, default=0)  # smoke test
    a = ap.parse_args()

    HF = "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{}/0000.parquet"
    def load():
        qs = []
        d = pd.read_parquet(HF.format("HuggingFaceH4/MATH-500", "default/test"))
        qs += [("math500", r.unique_id, r.problem, str(r.answer)) for r in d.itertuples()]
        d = pd.read_parquet(HF.format("openai/gsm8k", "main/test"))
        idx = sorted(random.Random(0).sample(range(len(d)), 500))
        qs += [("gsm8k", f"gsm8k_{i}", d.question[i], d.answer[i].split("####")[-1].strip().replace(",", "")) for i in idx]
        d = pd.read_parquet(HF.format("HuggingFaceH4/aime_2024", "default/train"))
        qs += [("aime24", f"aime24_{r.id}", r.problem, str(r.answer)) for r in d.itertuples()]
        d = pd.read_parquet(HF.format("yentinglin/aime_2025", "default/train"))
        qs += [("aime25", f"aime25_{r.id}", r.problem, str(r.answer)) for r in d.itertuples()]
        d = pd.read_parquet(HF.format("math-ai/amc23", "default/test"))
        qs += [("amc23", f"amc23_{r.id}", r.question, str(r.answer)) for r in d.itertuples()]
        d = pd.read_parquet(HF.format("Hothan/OlympiadBench", "OE_TO_maths_en_COMP/train"))
        qs += [("olympiad", f"olymp_{r.id}", (r.context + "\n" if isinstance(r.context, str) and r.context else "") + r.question,
                json.dumps(list(r.final_answer))) for r in d.itertuples()]
        return qs

    qs = load()
    if a.limit: qs = qs[:a.limit] if a.limit > 0 else qs
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try: done.add(json.loads(line)["qid"])
            except Exception: pass
    todo = [q for q in qs if q[1] not in done]
    print(f"[{a.tag}] {len(qs)} questions, {len(done)} done, {len(todo)} to go", flush=True)

    llm = LLM(model=a.model, dtype="half", max_model_len=a.max_tokens + 1536, gpu_memory_utilization=0.92,
              enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    INSTR = "\nPlease reason step by step, and put your final answer within \\boxed{}."
    is_qwen3 = "Qwen3" in a.model
    def prompt_ids(p):
        kw = {"enable_thinking": True} if is_qwen3 else {}
        s = tok.apply_chat_template([{"role": "user", "content": p + INSTR}], tokenize=False, add_generation_prompt=True, **kw)
        return tok(s, add_special_tokens=False)["input_ids"]
    THINK_END = tok.convert_tokens_to_ids("</think>")
    FORCE = tok("\n</think>\n\n**Final Answer**\n\\boxed{", add_special_tokens=False)["input_ids"]
    CKPT = [256, 512, 768, 1024, 1536, 2048, 3072]
    sp = SamplingParams(n=a.n, temperature=0.6, top_p=0.95, top_k=20 if is_qwen3 else -1,
                        max_tokens=a.max_tokens, seed=1234)
    pp = SamplingParams(n=1, temperature=0.0, max_tokens=40)

    def boxed(s):
        i = s.rfind("\\boxed{")
        if i < 0: return None
        j, depth, out = i + 7, 1, []
        while j < len(s):
            c = s[j]
            if c == "{": depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0: return "".join(out)
            out.append(c); j += 1
        return None

    f = open(a.out, "a")
    t0 = time.time(); ntok = 0
    for c0 in range(0, len(todo), a.chunk):
        if time.time() > a.deadline:
            print(f"[{a.tag}] deadline reached, stopping", flush=True); break
        chunk = todo[c0:c0 + a.chunk]
        pids = [prompt_ids(q[2]) for q in chunk]
        outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in pids], sp, use_tqdm=False)
        probes, pmap = [], []
        recs = []
        for qi, (q, p, o) in enumerate(zip(chunk, pids, outs)):
            samples = []
            for s in o.outputs:
                ids = list(s.token_ids); ntok += len(ids)
                tl = ids.index(THINK_END) if THINK_END in ids else len(ids)
                samples.append({"text": s.text, "n_tokens": len(ids), "think_tokens": tl,
                                "finish": s.finish_reason, "pred": boxed(s.text)})
            recs.append({"bench": q[0], "qid": q[1], "gold": q[3], "model": a.tag, "prompt_tokens": len(p),
                         "samples": samples, "probes": {}})
            ids0 = list(o.outputs[0].token_ids)
            tl0 = samples[0]["think_tokens"]
            for k in CKPT:
                if k < tl0:
                    probes.append(TokensPrompt(prompt_token_ids=p + ids0[:k] + FORCE)); pmap.append((qi, k))
        if probes:
            pouts = llm.generate(probes, pp, use_tqdm=False)
            for (qi, k), po in zip(pmap, pouts):
                recs[qi]["probes"][str(k)] = boxed("\\boxed{" + po.outputs[0].text)
        for r in recs: f.write(json.dumps(r) + "\n")
        f.flush()
        el = time.time() - t0
        print(f"[{a.tag}] {c0 + len(chunk)}/{len(todo)} q, {ntok/el:.0f} gen tok/s, {el/60:.1f} min", flush=True)
    f.close()
    print(f"[{a.tag}] finished", flush=True)

if __name__ == "__main__":
    main()
