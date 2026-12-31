"""Gera colab_moe_roberta.ipynb a partir de nucleo.py e das células abaixo."""
import json

import os
AQUI = os.path.dirname(os.path.abspath(__file__))
nucleo = open(os.path.join(AQUI, "nucleo.py")).read()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


cells = [
md("""
# Validação da Mistura de Especialistas com RoBERTa (GPU)

Complemento do artigo *Validação de uma Mistura de Especialistas para classificação de issues no
ecossistema Web3* ([repositório](https://github.com/karlaharyanna/MoEWeb3BlockSet)).

Este notebook roda a parte que exige GPU:

| Modelo | O que é |
|---|---|
| `dense` | RoBERTa pré-treinado com ajuste fino denso (baseline da literatura) |
| `headmoe` | RoBERTa com a mesma cabeça MoE do artigo (4 especialistas, top-2) |
| `upcycled` | MoE **dentro** do Transformer: a *feed-forward* das 4 últimas camadas vira 4 especialistas copiados da original (*sparse upcycling*), com roteamento top-2 por token |
| `llm` | LLM classificando sem exemplos (*zero-shot*) |

**Como usar:** `Ambiente de execução → Alterar o tipo de ambiente → GPU (T4 serve)`, depois
`Ambiente de execução → Executar tudo`. Se o repositório estiver privado, a célula 4 pede
que você envie os arquivos `e1_titulos.parquet` e `e2_sem_templates.parquet`. No fim, baixe o arquivo `resultados_colab.zip` e envie
para incluir os números no artigo.

Tempo estimado numa T4: cerca de 12 min por execução de RoBERTa no E2 e 4 min no E1. Com os
valores padrão (2 recortes × 3 modelos × 3 sementes + LLM), são cerca de 3 a 4 horas. Os
resultados de cada execução são salvos à medida que terminam: se o Colab desconectar, rode de
novo e as execuções prontas são puladas (com o Google Drive montado, nada se perde).
"""),
code("""
#@title 1. Configuração
DATASETS = ["e2_sem_templates", "e1_titulos"]   #@param
MODELOS = ["dense", "headmoe", "upcycled"]      #@param
SEMENTES = [0, 1, 2]                            #@param
MODELO_BASE = "roberta-base"                    #@param {type:"string"}
LLM = "Qwen/Qwen2.5-1.5B-Instruct"              #@param {type:"string"}
RODAR_LLM = True                                #@param {type:"boolean"}
EPOCAS = 3                                      #@param {type:"integer"}
USAR_DRIVE = True                               #@param {type:"boolean"}
MAXLEN = {"e1_titulos": 48, "e2_sem_templates": 128}
REPO = "karlaharyanna/Blockchain_IA"
"""),
code("""
#@title 2. Instalação, GPU e pasta de resultados
!pip -q install -U transformers accelerate
import os, torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NENHUMA (ative a GPU!)")
if USAR_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    SAIDA = "/content/drive/MyDrive/blockchain_ia_colab"
else:
    SAIDA = "/content/resultados_colab"
os.makedirs(SAIDA, exist_ok=True)
print("Resultados em", SAIDA)
"""),
code("#@title 3. Código (modelos, treino, métricas)\n" + nucleo),
code("""
#@title 4. Dados processados (mesmas divisões por repositório do artigo)
import urllib.request
DADOS = {}
for ds in DATASETS:
    dst = f"/content/{ds}.parquet"
    if not os.path.exists(dst):
        for ramo in ["main", "experimentos-moe"]:
            try:
                urllib.request.urlretrieve(f"https://github.com/{REPO}/raw/{ramo}/data/{ds}.parquet", dst)
                break
            except Exception as e:
                print("não achei no ramo", ramo, "-", e)
    if not os.path.exists(dst):
        # repositório privado ou sem internet: envie o arquivo (pasta data/ do repositório)
        print(f"Envie o arquivo {ds}.parquet:")
        from google.colab import files
        up = files.upload()
        for nome, conteudo in up.items():
            open(f"/content/{nome}", "wb").write(conteudo)
    d = pd.read_parquet(dst)
    DADOS[ds] = d
    print(ds, len(d), d.split.value_counts().to_dict())
"""),
code("""
#@title 5. Treino e avaliação dos modelos RoBERTa
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODELO_BASE)
for ds in DATASETS:
    d = DADOS[ds]
    tr, va, te = [np.where(d.split == s)[0] for s in ["train", "val", "test"]]
    cm = np.where(d.src == "community")[0]
    ids, att = tokenize(tok, d.text.tolist(), MAXLEN[ds])
    y = torch.tensor(d.label.values)
    for kind in MODELOS:
        for seed in SEMENTES:
            nome = f"{SAIDA}/{ds}__{kind}__s{seed}.npz"
            if os.path.exists(nome):
                print("pronto:", nome); continue
            print(f"== {ds} {kind} semente {seed}")
            model = Model(MODELO_BASE, kind)
            log = []
            t0 = time.time()
            best = train(model, ids[tr], att[tr], y[tr], ids[va], att[va], y[va], seed,
                         epochs=EPOCAS, log=log)
            sec = time.time() - t0
            pte, gte, ate = predict(model, ids[te], att[te])
            pcm, gcm, acm = predict(model, ids[cm], att[cm])
            tot = sum(p.numel() for p in model.parameters())
            arr = dict(p_te=pte, p_cm=pcm, sec=np.array(sec), val=np.array(best),
                       params=np.array(tot))
            if gte is not None: arr.update(g_te=gte, g_cm=gcm)
            if ate is not None: arr.update(a_te=ate, a_cm=acm)
            np.savez_compressed(nome, **arr)
            json.dump(log, open(nome.replace(".npz", ".log.json"), "w"))
            print(f"   teste {f1m(y[te].numpy(), pte.argmax(1)):.4f}  comunidade "
                  f"{f1m(y[cm].numpy(), pcm.argmax(1)):.4f}  ({sec/60:.1f} min)")
            del model; torch.cuda.empty_cache()
"""),
code("""
#@title 6. LLM sem exemplos (zero-shot)
if RODAR_LLM:
    for ds in DATASETS:
        nome = f"{SAIDA}/{ds}__llm.npz"
        if os.path.exists(nome):
            print("pronto:", nome); continue
        d = DADOS[ds]
        te = np.where(d.split == "test")[0]; cm = np.where(d.src == "community")[0]
        t0 = time.time()
        pte = llm_zero_shot(LLM, d.text.values[te].tolist())
        pcm = llm_zero_shot(LLM, d.text.values[cm].tolist())
        np.savez_compressed(nome, y_te=pte, y_cm=pcm, sec=np.array(time.time() - t0))
        print(ds, "LLM teste", f1m(d.label.values[te], pte), "comunidade", f1m(d.label.values[cm], pcm))
"""),
code("""
#@title 7. Consolidação dos resultados (mesmas métricas do artigo)
import collections, glob, zipfile
R = {"modelo_base": MODELO_BASE, "llm": LLM, "epocas": EPOCAS, "recortes": {}}
for ds in DATASETS:
    d = DADOS[ds]
    te = np.where(d.split == "test")[0]; cm = np.where(d.src == "community")[0]
    yt, yc = d.label.values[te], d.label.values[cm]
    bt, bc = cluster_boot(d.repo.values[te]), cluster_boot(d.repo.values[cm])
    cat = d.category.fillna("Sem categoria").values
    vc = collections.Counter(cat[d.src.values == "provider"])
    keep = {c for c, n in vc.items() if n >= 300 and c != "Sem categoria"}
    cg = np.array([c if c in keep else "Outras" for c in cat])
    ct = cg[te]
    ce = [c for c, n in collections.Counter(ct).items() if n >= 100 and c != "Outras"]
    src = np.r_[np.zeros(len(te)), np.ones(len(cm))]
    out = {}
    for kind in MODELOS:
        fs = [f"{SAIDA}/{ds}__{kind}__s{s}.npz" for s in SEMENTES]
        fs = [f for f in fs if os.path.exists(f)]
        if not fs: continue
        A = [dict(np.load(f)) for f in fs]
        pt = [a["p_te"].argmax(1) for a in A]; pc = [a["p_cm"].argmax(1) for a in A]
        r = {"n_sementes": len(A), "teste": summary(yt, pt, bt), "pc": summary(yc, pc, bc),
             "auprc": float(np.mean([np.mean([average_precision_score(yt == c, a["p_te"][:, c])
                                               for c in range(3)]) for a in A])),
             "f1_classe_teste": np.mean([f1c(yt, p) for p in pt], 0).tolist(),
             "f1_classe_pc": np.mean([f1c(yc, p) for p in pc], 0).tolist(),
             "min_por_execucao": float(np.mean([a["sec"] for a in A]) / 60),
             "parametros": int(A[0]["params"])}
        per = {c: float(np.mean([f1m(yt[ct == c], p[ct == c]) for p in pt])) for c in ce}
        w = min(per, key=per.get); r["pior_camada"] = [w, per[w]]
        key = "g_te" if "g_te" in A[0] else ("a_te" if "a_te" in A[0] else None)
        if key:
            def dom(a, k):
                v = a[k]; return v.argmax(1) if v.ndim == 2 else v
            kc = key.replace("te", "cm")
            r["nmi"] = {"classe": float(np.mean([NMI(yt, dom(a, key)) for a in A])),
                        "camada": float(np.mean([NMI(ct, dom(a, key)) for a in A])),
                        "origem": float(np.mean([NMI(src, np.r_[dom(a, key), dom(a, kc)]) for a in A]))}
        out[kind] = r
    if "dense" in out:
        for kind in out:
            if kind == "dense": continue
            n = min(out[kind]["n_sementes"], out["dense"]["n_sementes"])
            A = [dict(np.load(f"{SAIDA}/{ds}__{kind}__s{s}.npz"))["p_te"].argmax(1) for s in SEMENTES[:n]]
            B = [dict(np.load(f"{SAIDA}/{ds}__dense__s{s}.npz"))["p_te"].argmax(1) for s in SEMENTES[:n]]
            dif = [np.mean([f1m(yt[b], p[b]) for p in A]) - np.mean([f1m(yt[b], p[b]) for p in B]) for b in bt]
            out[kind]["dif_vs_denso_teste"] = {"mean": float(np.mean([f1m(yt, p) for p in A]) - np.mean([f1m(yt, p) for p in B])),
                                              "ci": [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))]}
    f = f"{SAIDA}/{ds}__llm.npz"
    if os.path.exists(f):
        a = dict(np.load(f))
        out["llm"] = {"teste": summary(yt, [a["y_te"]], bt), "pc": summary(yc, [a["y_cm"]], bc),
                      "f1_classe_teste": f1c(yt, a["y_te"]), "min": float(a["sec"]) / 60}
    R["recortes"][ds] = out
json.dump(R, open(f"{SAIDA}/resultados_colab.json", "w"), indent=1)
with zipfile.ZipFile("/content/resultados_colab.zip", "w") as z:
    for f in glob.glob(f"{SAIDA}/*"):
        if not f.endswith(".zip"):
            z.write(f, os.path.basename(f))
print(json.dumps({ds: {k: (v["teste"]["mean"], v["pc"]["mean"]) for k, v in o.items()}
                  for ds, o in R["recortes"].items()}, indent=1))
try:
    from google.colab import files
    files.download("/content/resultados_colab.zip")
except Exception:
    print("Baixe /content/resultados_colab.zip pelo painel de arquivos.")
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(os.path.join(AQUI, "colab_moe_roberta.ipynb"), "w"), indent=1, ensure_ascii=False)
print("ok")
