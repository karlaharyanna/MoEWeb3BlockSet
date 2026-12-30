# ============================================================================
# Núcleo do notebook do Colab (versão 6): RoBERTa pré-treinado com
#   dense    - ajuste fino denso (cabeça linear sobre a média dos estados)
#   headmoe  - mesma cabeça MoE do artigo (4 especialistas, top-2) sobre o RoBERTa
#   upcycled - MoE DENTRO do Transformer: a feed-forward das últimas camadas vira
#              4 especialistas copiados da original (sparse upcycling),
#              roteamento top-2 por token e perda de balanceamento
# e um LLM classificando sem exemplos (zero-shot).
# ============================================================================
import os, json, time, math, copy, re, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score, average_precision_score
from sklearn.metrics import normalized_mutual_info_score as NMI

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["bug", "feature", "question"]


# ------------------------------------------------------------------ métricas
def f1m(yt, yp):
    return float(f1_score(yt, yp, average="macro", labels=[0, 1, 2], zero_division=0))


def f1c(yt, yp):
    return f1_score(yt, yp, average=None, labels=[0, 1, 2], zero_division=0).tolist()


def cluster_boot(repos, B=1000, seed=0):
    rng = np.random.RandomState(seed)
    u, inv = np.unique(repos, return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(u))]
    return [np.concatenate([mem[i] for i in rng.randint(0, len(u), len(u))]) for _ in range(B)]


def summary(yt, preds, boots):
    vals = [f1m(yt, p) for p in preds]
    bs = [np.mean([f1m(yt[b], p[b]) for p in preds]) for b in boots]
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals)),
            "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "per_seed": vals}


# ------------------------------------------------------------------ cabeças
class Expert(nn.Module):
    def __init__(self, d, m):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, m), nn.GELU(), nn.Linear(m, d))

    def forward(self, h):
        return self.net(h)


class MoEHead(nn.Module):
    def __init__(self, d, K=4, k=2, m=None):
        super().__init__()
        m = m or d
        self.K, self.k = K, k
        self.experts = nn.ModuleList([Expert(d, m) for _ in range(K)])
        self.wg = nn.Linear(d, K, bias=False)
        self.wn = nn.Linear(d, K, bias=False)
        nn.init.zeros_(self.wg.weight); nn.init.zeros_(self.wn.weight)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 3)

    def forward(self, h):
        z = self.wg(h)
        if self.training:
            z = z + torch.randn_like(z) * F.softplus(self.wn(h))
        top, idx = z.topk(self.k, -1)
        g = F.softmax(torch.full_like(z, float("-inf")).scatter(-1, idx, top), -1)
        E = torch.stack([e(h) for e in self.experts], 1)
        o = (g.unsqueeze(-1) * E).sum(1)
        Fk = F.one_hot(g.argmax(-1), self.K).float().mean(0)
        bal = self.K * (Fk * F.softmax(z, -1).mean(0)).sum()
        return self.out(self.ln(h + o)), g, bal


class DenseHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(d, 3)

    def forward(self, h):
        return self.out(self.drop(h)), None, torch.zeros((), device=h.device)


# --------------------------------------------- MoE dentro do Transformer
class UpcycledFFN(nn.Module):
    """Substitui output.dense de uma camada do RoBERTa (com intermediate
    trocado por identidade): cada especialista é uma cópia da feed-forward
    original (Linear d->4d, GELU, Linear 4d->d). Roteamento top-k por token."""

    def __init__(self, inter_dense, act, out_dense, K=4, k=2):
        super().__init__()
        self.K, self.k = K, k
        self.experts = nn.ModuleList()
        for _ in range(K):
            self.experts.append(nn.ModuleDict({
                "up": copy.deepcopy(inter_dense), "down": copy.deepcopy(out_dense)}))
        self.act = act
        d = out_dense.out_features
        self.wg = nn.Linear(d, K, bias=False)
        self.wn = nn.Linear(d, K, bias=False)
        nn.init.normal_(self.wg.weight, std=0.02); nn.init.zeros_(self.wn.weight)
        self.mask = None          # definido antes de cada forward
        self.last_bal = None
        self.last_assign = None

    def forward(self, x):
        B, L, d = x.shape
        xf = x.reshape(-1, d)
        valid = (self.mask.reshape(-1).bool() if self.mask is not None
                 else torch.ones(B * L, dtype=torch.bool, device=x.device))
        z = self.wg(xf)
        if self.training:
            z = z + torch.randn_like(z) * F.softplus(self.wn(xf))
        top, idx = z.topk(self.k, -1)
        gates = F.softmax(top, -1)
        out = torch.zeros_like(xf)
        for e in range(self.K):
            sel = (idx == e) & valid.unsqueeze(-1)
            rows = sel.any(-1).nonzero().squeeze(-1)
            if rows.numel() == 0:
                continue
            w = (gates * sel.to(gates.dtype)).sum(-1)[rows].unsqueeze(-1)
            ex = self.experts[e]
            y = ex["down"](self.act(ex["up"](xf[rows])))
            out = out.index_add(0, rows, (w * y).to(out.dtype))
        pv = F.softmax(z.float(), -1)[valid]
        Fk = F.one_hot(idx[valid, 0], self.K).float().mean(0)
        self.last_bal = self.K * (Fk * pv.mean(0)).sum()
        self.last_assign = idx[:, 0].reshape(B, L).detach()
        return out.reshape(B, L, d)


def upcycle(roberta, last_n=4, K=4, k=2):
    moes = []
    layers = roberta.encoder.layer
    for layer in layers[-last_n:]:
        inter = layer.intermediate
        act = inter.intermediate_act_fn if hasattr(inter, "intermediate_act_fn") else nn.GELU()
        m = UpcycledFFN(inter.dense, act, layer.output.dense, K, k)
        layer.intermediate = nn.Identity()
        layer.output.dense = m
        moes.append(m)
    return moes


class Model(nn.Module):
    def __init__(self, name, kind, last_n=4):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(name)
        d = self.enc.config.hidden_size
        self.kind = kind
        self.moes = upcycle(self.enc, last_n) if kind == "upcycled" else []
        self.head = MoEHead(d) if kind == "headmoe" else DenseHead(d)

    def forward(self, ids, att):
        for m in self.moes:
            m.mask = att
        s = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        a = att.unsqueeze(-1).to(s.dtype)
        h = (s * a).sum(1) / a.sum(1).clamp(min=1)
        lo, g, bal = self.head(h)
        if self.moes:
            bal = bal + sum(m.last_bal for m in self.moes) / len(self.moes)
        return lo, g, bal


# ------------------------------------------------------------------ treino
def batches(n, bs, shuffle, gen=None):
    idx = np.arange(n)
    if shuffle:
        gen.shuffle(idx)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def tokenize(tok, texts, maxlen):
    enc = tok(list(texts), truncation=True, max_length=maxlen, padding="max_length",
              return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def predict(model, ids, att, bs=64):
    model.eval()
    P, G, A = [], [], []
    with torch.no_grad(), torch.autocast(DEV, enabled=(DEV == "cuda")):
        for b in batches(len(ids), bs, False):
            x, a = ids[b].to(DEV), att[b].to(DEV)
            L = int(a.sum(1).max())
            lo, g, _ = model(x[:, :L], a[:, :L])
            P.append(F.softmax(lo.float(), -1).cpu())
            if g is not None:
                G.append(g.float().cpu())
            if model.moes:  # especialista mais frequente por documento (última camada MoE)
                asg = model.moes[-1].last_assign
                doc = [torch.bincount(asg[i][a[i, :L].bool()], minlength=4).argmax().item()
                       for i in range(len(b))]
                A.append(torch.tensor(doc))
    return (torch.cat(P).numpy(), torch.cat(G).numpy() if G else None,
            torch.cat(A).numpy() if A else None)


def train(model, ids, att, y, vids, vatt, vy, seed, epochs=3, bs=32, lr=2e-5,
          lr_head=1e-3, lam=0.01, log=None):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    gen = np.random.RandomState(seed)
    model.to(DEV)
    cnt = np.bincount(y.numpy(), minlength=3).astype(float)
    w = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float, device=DEV)
    new = list(model.head.parameters()) + [p for m in model.moes for p in
                                           list(m.wg.parameters()) + list(m.wn.parameters())]
    new_ids = {id(p) for p in new}
    base = [p for p in model.parameters() if id(p) not in new_ids]
    opt = torch.optim.AdamW([{"params": base, "lr": lr}, {"params": new, "lr": lr_head}],
                            weight_decay=0.01)
    steps = epochs * math.ceil(len(ids) / bs)
    warm = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    scaler = torch.amp.GradScaler(enabled=(DEV == "cuda"))
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); t0 = time.time(); tl, nb = 0.0, 0
        for b in batches(len(ids), bs, True, gen):
            x, a, yy = ids[b].to(DEV), att[b].to(DEV), y[b].to(DEV)
            L = int(a.sum(1).max())
            with torch.autocast(DEV, enabled=(DEV == "cuda")):
                lo, g, bal = model(x[:, :L], a[:, :L])
                loss = F.cross_entropy(lo.float(), yy, weight=w) + lam * bal
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += float(loss.detach()); nb += 1
        pv, _, _ = predict(model, vids, vatt)
        f = f1m(vy.numpy(), pv.argmax(1))
        if log is not None:
            log.append({"epoch": ep, "train_loss": tl / nb, "val_f1": f, "sec": time.time() - t0})
        print(f"  época {ep}: perda {tl / nb:.4f}  F1 val {f:.4f}  ({time.time() - t0:.0f}s)")
        if f > best:
            best = f
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


# ---------------------------------------------------------- LLM zero-shot
PROMPT = ("Classify the following GitHub issue from a blockchain project as exactly one of: "
          "bug, feature, question.\nAnswer with a single word.\n\nIssue:\n{text}\n\nAnswer:")


def llm_zero_shot(name, texts, maxchars=1500, bs=16):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to(DEV).eval()
    preds = []
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        msgs = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(text=t[:maxchars])}],
                                        tokenize=False, add_generation_prompt=True) for t in chunk]
        enc = tok(msgs, return_tensors="pt", padding=True).to(DEV)
        with torch.no_grad():
            out = lm.generate(**enc, max_new_tokens=4, do_sample=False)
        for o in out[:, enc["input_ids"].shape[1]:]:
            a = tok.decode(o, skip_special_tokens=True).strip().lower()
            preds.append(0 if "bug" in a else 1 if "feat" in a else 2 if "quest" in a else 0)
        if i % (bs * 20) == 0:
            print(f"  LLM: {i}/{len(texts)}")
    del lm; torch.cuda.empty_cache()
    return np.array(preds)
