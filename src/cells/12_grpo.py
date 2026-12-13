# ======================= BC-GRPO v4: budget-conditioned constrained GRPO =======================
# v3: each step samples ONE level; rollouts are decoded inside that level's token window (CAPS), so length
# cannot collapse; the Lagrangian keeps the TRUE BITS under the budget (bits per token vary with content).
# For every length level k:  max E[F(x, y)]  s.t.  E[rate(y) / B_k] <= 1
#   reward     R_i = F_i - lambda_k * g_i,  g_i = rate(y_i) / B_k - 1         (Lagrangian, per level)
#   advantage  A_i = (R_i - mean_group R) / (std_group R + eps)             (G samples of one prompt)
#   loss       token-mean of -min(r_t A_i, clip(r_t, 1-eps, 1+eps) A_i) + beta * KL_k3(pi || pi_SFT)
#   dual step  lambda_k <- clip(lambda_k + eta * mean_{i in k} g_i, 0, lambda_max)
def seq_logprobs(model, enc_ids, enc_mask, labels):
    with torch.autocast("cuda", dtype=AMP, enabled=AMP is not None):
        logits = model(input_ids=enc_ids, attention_mask=enc_mask, labels=labels).logits
    logp = torch.log_softmax(logits.float(), -1)
    mask = labels != -100
    return logp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask, mask

def run_hparams(name):
    base = name.split("_s")[0] if name.startswith("bc_grpo_s") else name
    h = dict(GRPO, constraint="lagrange", rate_signal="bits", seed=SEED)
    h.update(RUN_SPECS[base])
    if name.startswith("bc_grpo_s"):
        h["seed"] = int(name.split("_s")[1])
    return h

def train_grpo(name):
    out, ck = f"{RUNS}/B_{VER}{name}", f"{RUNS}/B_{VER}{name}_ckpt"
    if os.path.exists(f"{out}/done.json"):
        print(f"[{name}] finished earlier, skipping"); return
    if DEV == "cpu":
        raise StopSession(f"{name} needs a GPU")
    h = run_hparams(name); steps = CFG["steps"]
    B = BUDGETS[h["rate_signal"]]; levels = CFG["levels"]
    budget = {L: B["levels"][str(L)]["budget"] for L in levels}
    os.makedirs(out, exist_ok=True)
    st = json.load(open(f"{ck}/state.json")) if os.path.exists(f"{ck}/state.json") else None
    tok = SK_TOK
    policy = AutoModelForSeq2SeqLM.from_pretrained(ck if st else SKETCHER).to(DEV)
    policy.eval()      # dropout off for the whole run: rollout and update see the same policy
    ref = AutoModelForSeq2SeqLM.from_pretrained(SKETCHER).to(DEV).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=h["lr"], weight_decay=0.0)
    if st:
        opt.load_state_dict(torch.load(f"{ck}/optim.pt", map_location=DEV))
        lam = {int(k): v for k, v in st["lambda"].items()}; step0, best = st["step"], st["best"]
        random.setstate((st["py_rng"][0], tuple(st["py_rng"][1]), st["py_rng"][2]))
        np.random.seed(st["step"] + h["seed"]); torch.manual_seed(st["step"] + h["seed"])
        print(f"[{name}] resuming at step {step0}")
    else:
        set_seed(h["seed"]); lam = {L: h["lambda_init"] for L in levels}; step0, best = 0, -1e9
    train = load_corpus(DATASET, "train", CFG["n_train"], seed=h["seed"])
    val = load_corpus(DATASET, "validation", CFG["n_eval"], seed=h["seed"] + 1)
    json.dump({"name": name, "hparams": h, "budgets": budget}, open(f"{out}/run_config.json", "w"), indent=2)
    log = open(f"{out}/train_log.jsonl", "a")

    def save_ckpt(step):
        os.makedirs(ck, exist_ok=True)
        policy.save_pretrained(ck); torch.save(opt.state_dict(), f"{ck}/optim.pt")
        json.dump({"step": step, "best": best, "lambda": lam, "py_rng": list(random.getstate())},
                  open(f"{ck}/state.json", "w"))

    def evaluate(step):
        nonlocal best
        res = {}
        for L in levels:
            outs = gen_capped(policy, [r["doc"] for r in val], L, num_beams=4)
            c = reward_components([r["doc"] for r in val], outs, [r["ref"] for r in val], h)
            res[L] = {"fid": float(c["fid"].mean()), "sem": float(c["sem"].mean()), "nli": float(c["nli"].mean()),
                      "flu": float(c["flu"].mean()), "bits": float(c["bits"].mean()), "rate": float(c["rate"].mean()),
                      "adherence": float((c["rate"] <= budget[L]).mean()),
                      "in_band": float(((c["rate"] <= budget[L]) & (c["rate"] >= h["band_low"] * budget[L])).mean()),
                      "util": float((c["rate"] / budget[L]).mean())}
        fid = np.mean([v["fid"] for v in res.values()]); adh = np.mean([v["adherence"] for v in res.values()])
        band = np.mean([v["in_band"] for v in res.values()])
        score = float(fid - 2.0 * max(0.0, h["adherence_target"] - adh))     # best fidelity that keeps the budget
        rec = {"step": step, "eval": res, "score": score}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"[{name}] eval step {step}: fidelity {fid:.4f} adherence {adh:.3f} in-band {band:.3f} score {score:.4f} | "
              + " ".join(f"L{L}: {v['rate']:.0f}/{budget[L]:.0f}" for L, v in res.items()))
        if score > best:
            best = score; policy.save_pretrained(out); tok.save_pretrained(out)
            json.dump({"step": step, "score": score, "lambda": lam}, open(f"{out}/best.json", "w"), indent=2)

    if step0 == 0:
        evaluate(0)
    t_step = None
    for step in range(step0 + 1, steps + 1):
        need = (t_step or 30) / 3600 * 2 + 0.25                 # time for a checkpoint and a margin
        if hours_left() < need:
            save_ckpt(step - 1)
            raise StopSession(f"{name}: stopped at step {step - 1}/{steps}; it resumes there next session")
        t0 = time.time()
        Lstep = random.choice(levels); mn, mx = CAPS[Lstep]
        batch = random.sample(train, CFG["Q"]); lv = [Lstep] * len(batch)
        G = CFG["G"]
        docs = [r["doc"] for r in batch for _ in range(G)]; refs = [r["ref"] for r in batch for _ in range(G)]
        Ls = [L for L in lv for _ in range(G)]
        enc_q = tok([prompt(r["doc"], L) for r, L in zip(batch, lv)], max_length=h["max_src"], truncation=True,
                    padding=True, return_tensors="pt").to(DEV)
        with torch.no_grad():
            gen = policy.generate(**enc_q, do_sample=True, top_p=h["top_p"], temperature=h["temperature"],
                                  num_return_sequences=G, min_new_tokens=mn, max_new_tokens=mx)
        lab = gen[:, 1:].clone()
        for i in range(lab.shape[0]):
            e = (lab[i] == tok.eos_token_id).nonzero()
            if len(e):
                lab[i, e[0, 0] + 1:] = -100
        lab[lab == tok.pad_token_id] = -100
        outs = [t.strip() for t in tok.batch_decode(gen, skip_special_tokens=True)]
        c = reward_components(docs, outs, refs, h)
        u = np.array([c["rate"][i] / budget[Ls[i]] for i in range(len(outs))])
        g, g_lo = u - 1, h["band_low"] - u            # over budget > 0 ; under-using the budget > 0 (logged)
        if h["constraint"] == "lagrange":
            pen = np.array([lam[Ls[i]] * g[i] for i in range(len(outs))])
        elif h["constraint"] == "fixed":
            pen = h["fixed_penalty"] * np.maximum(0, g)
        else:
            pen = np.zeros_like(g)
        reward = c["fid"] - pen
        adv = np.zeros_like(reward)
        for q in range(CFG["Q"]):
            s = slice(q * G, (q + 1) * G)
            adv[s] = (reward[s] - reward[s].mean()) / (reward[s].std() + 1e-4)
        enc = tok([prompt(d, L) for d, L in zip(docs, Ls)], max_length=h["max_src"], truncation=True,
                  padding=True, return_tensors="pt").to(DEV)
        A = torch.tensor(adv, dtype=torch.float32, device=DEV)
        n_tok = max(1, (lab != -100).sum().item())
        opt.zero_grad(); kl_sum = 0.0
        for i in range(0, len(outs), h["mb"]):
            sl = slice(i, i + h["mb"])
            lp, m = seq_logprobs(policy, enc.input_ids[sl], enc.attention_mask[sl], lab[sl])
            ratio = torch.exp(lp - lp.detach())                  # one update per batch: ratio = 1, gradient kept
            adv_t = A[sl].unsqueeze(1)
            pg = -torch.min(ratio * adv_t, torch.clamp(ratio, 1 - h["clip"], 1 + h["clip"]) * adv_t)
            loss = (pg * m).sum() / n_tok
            if h["beta"] > 0:
                with torch.no_grad():
                    rlp, _ = seq_logprobs(ref, enc.input_ids[sl], enc.attention_mask[sl], lab[sl])
                d = rlp - lp
                kl = torch.exp(d) - d - 1                          # k3 estimator, >= 0
                loss = loss + h["beta"] * (kl * m).sum() / n_tok
                kl_sum += (kl * m).sum().item()
            if torch.isfinite(loss):
                loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if h["constraint"] == "lagrange":
            for L in set(lv):
                gi = g[[i for i in range(len(outs)) if Ls[i] == L]]
                lam[L] = float(np.clip(lam[L] + h["lambda_lr"] * gi.mean(), 0.0, h["lambda_max"]))
        t_step = time.time() - t0 if t_step is None else 0.9 * t_step + 0.1 * (time.time() - t0)
        rec = {"step": step, "reward": float(reward.mean()), "fid": float(c["fid"].mean()), "sem": float(c["sem"].mean()),
               "nli": float(c["nli"].mean()), "flu": float(c["flu"].mean()), "bits": float(c["bits"].mean()),
               "adherence": float((g <= 0).mean()), "in_band": float(((g <= 0) & (g_lo <= 0)).mean()),
               "util": float(u.mean()), "kl": kl_sum / n_tok, "level": Lstep,
               "lambda": {str(k): round(v, 4) for k, v in lam.items()}, "sec": round(time.time() - t0, 2)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 10 == 0 or step == step0 + 1:
            print(f"[{name}] step {step}/{steps} reward {rec['reward']:.3f} fid {rec['fid']:.3f} "
                  f"bits {rec['bits']:.0f} adh {rec['adherence']:.2f} band {rec['in_band']:.2f} util {rec['util']:.2f} kl {rec['kl']:.4f} "
                  f"L{Lstep} lambda {rec['lambda']} | {t_step:.1f} s/step, {hours_left():.2f} h left")
        if step % CFG["eval_every"] == 0:
            evaluate(step)
        if step % h["ckpt_every"] == 0 and step < steps:
            save_ckpt(step)
    if steps % CFG["eval_every"]:
        evaluate(steps)
    policy.save_pretrained(f"{out}/final"); tok.save_pretrained(f"{out}/final")   # last weights, for reference
    json.dump({"steps": steps, "best_score": best}, open(f"{out}/done.json", "w"))
    shutil.rmtree(ck, ignore_errors=True)                     # free disk: the best model is in `out`
    del policy, ref, opt; torch.cuda.empty_cache()
    print(f"[{name}] done -> {out}")
