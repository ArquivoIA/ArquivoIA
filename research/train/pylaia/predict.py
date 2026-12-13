# Inferência do PyLaia (env pylaia, Python 3.10).
#
# Uso, na pasta research/ (Anaconda Prompt):
#   conda activate pylaia
#   python train\pylaia\predict.py                          (experiência "base", conjunto de teste)
#   python train\pylaia\predict.py --nome lr1e3 --conjunto val
#   python train\pylaia\predict.py --checkpoint caminho\para\modelo.ckpt
#
# -> results/predictions_pylaia_<conjunto>.tsv (ficheiro, previsto, confianca), no mesmo formato
#    do TrOCR, para comparar com:   python evaluation\avaliar.py trocr pylaia   (env arquivoia)
# -> results/pylaia_<conjunto>_raw.txt: a saída original do pylaia-htr-decode-ctc
# -> mostra um CER/WER rápido, o tempo de inferência e a memória GPU máxima
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline.paths import PYLAIA_DATA, PYLAIA_MODEL, RESULTS, predictions_path, ler_json, conjunto
## as mesmas ferramentas do train.py (train/pylaia/train.py, nesta pasta)
from train import INFO, SYMS, comando, configuracao, juntar, melhor_epoca, MonitorGPU


## ---------------------------------------------------------------- CHECKPOINT

def melhor_do_checkpoint(ckpts):
    """O melhor checkpoint segundo o próprio treino: cada .ckpt guarda o estado do ModelCheckpoint
    (best_model_path / best_model_score). Lê-se o mais recente. Mais fiável do que o metrics.csv,
    que durante o treino só é escrito de vez em quando."""
    try:
        import warnings
        warnings.filterwarnings("ignore", message="No audio backend is available")  ## torchaudio, inofensivo
        import torch
        recente = max(ckpts, key=os.path.getmtime)
        ## checkpoint nosso (de confiança): o PyTorch >= 2.6 só abre os do Lightning com weights_only=False
        try:
            estado = torch.load(recente, map_location="cpu", weights_only=False)
        except TypeError:  ## PyTorch antigo, sem o argumento weights_only
            estado = torch.load(recente, map_location="cpu")
        for cb in (estado.get("callbacks") or {}).values():
            if isinstance(cb, dict) and cb.get("best_model_path"):
                nome = os.path.basename(str(cb["best_model_path"]).replace("\\", "/"))
                caminho = [c for c in ckpts if os.path.basename(c) == nome]
                score = cb.get("best_model_score")
                score = float(score) if score is not None else None
                if caminho:
                    m = re.search(r"epoch=(\d+)", nome)
                    return caminho[0], {"va_cer": score, "epoca": m.group(1) if m else None,
                                        "va_wer": None, "epocas_treinadas": None}
    except Exception as e:
        print(f"⚠️ Não consegui ler o melhor checkpoint dos .ckpt ({e}); uso o metrics.csv")
    return None, None


def escolher_checkpoint(exp):
    """O checkpoint com melhor va_cer: primeiro pelo estado guardado nos .ckpt, depois pelo
    metrics.csv. Se não o encontrar, devolve None e o PyLaia escolhe sozinho."""
    ckpts = glob.glob(os.path.join(exp, "**", "*.ckpt"), recursive=True)
    if not ckpts:
        raise SystemExit(f"❌ Não há checkpoints em {exp}. Treina primeiro:  python train\\pylaia\\train.py")
    ckpt, melhor = melhor_do_checkpoint(ckpts)
    if ckpt:
        return ckpt, melhor
    melhor = melhor_epoca(exp)
    if melhor and melhor["epoca"] is not None:
        epoca = str(int(float(melhor["epoca"])))
        ## nomes como "epoch=12-...ckpt" ou "12-...ckpt"
        candidatos = [c for c in ckpts if re.search(rf"(^|epoch=|[^\d]){epoca}([^\d]|$)", os.path.basename(c))
                      and "last" not in os.path.basename(c)]
        if len(candidatos) == 1:
            return candidatos[0], melhor
    return None, melhor


## ---------------------------------------------------------------- MÉTRICAS RÁPIDAS

def distancia(a, b):
    """Distância de Levenshtein entre duas sequências (sem precisar do jiwer neste env)."""
    ant = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(ant[j] + 1, cur[j - 1] + 1, ant[j - 1] + (x != y)))
        ant = cur
    return ant[-1]


def taxa(reais, previstos, por_palavra=False):
    seq = (lambda t: t.split()) if por_palavra else list
    erros = sum(distancia(seq(r), seq(p)) for r, p in zip(reais, previstos))
    return erros / max(1, sum(len(seq(r)) for r in reais))


## ---------------------------------------------------------------- SAÍDA DO PYLAIA

def ler_saida(linhas, com_confianca):
    """Cada linha do decode é "<id> [<confiança>] <texto>". Devolve {id: (texto, confiança)}."""
    out = {}
    for l in linhas:
        l = l.rstrip("\r\n")
        if not l.strip():
            continue
        partes = l.split(" ", 2) if com_confianca else l.split(" ", 1)
        img_id, conf, texto = partes[0], None, ""
        if com_confianca and len(partes) >= 2:
            try:
                conf = float(partes[1])
                texto = partes[2] if len(partes) > 2 else ""
            except ValueError:  ## não veio confiança: o 2.º campo já é texto
                texto = " ".join(partes[1:])
        elif len(partes) > 1:
            texto = partes[1]
        out[img_id] = (" ".join(texto.split()), conf)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Inferência do PyLaia.")
    p.add_argument("--nome", default="base", help="nome da experiência (pasta em models/pylaia/)")
    p.add_argument("--conjunto", default="test", choices=["val", "test"])
    p.add_argument("--checkpoint", help="ficheiro .ckpt (por omissão: o de melhor va_cer)")
    p.add_argument("--gpus", type=int, default=1, help="0 = CPU")
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows

    ## 1. DADOS E MODELO
    ids_path = os.path.join(PYLAIA_DATA, f"{args.conjunto}_ids.txt")
    for f in (INFO, SYMS, ids_path):
        if not os.path.exists(f):
            raise SystemExit(f"❌ Falta {f}. Corre primeiro:  python train\\pylaia\\prepare_dataset.py")
    info = ler_json(INFO)
    exp = os.path.join(PYLAIA_MODEL, args.nome)
    if not os.path.exists(os.path.join(exp, "model")):
        raise SystemExit(f"❌ Não existe o modelo {exp}\\model. Treina primeiro:  python train\\pylaia\\train.py --nome {args.nome}")

    if args.checkpoint:
        ckpt, melhor = os.path.abspath(args.checkpoint), melhor_epoca(exp)
    else:
        ckpt, melhor = escolher_checkpoint(exp)
    if melhor:
        cer = f"va_cer {melhor['va_cer']:.1%}" if melhor.get("va_cer") is not None else "va_cer ?"
        print(f"-> Melhor época no treino: {melhor['epoca']} ({cer})")
    print(f"-> Checkpoint: {ckpt or 'o melhor, escolhido pelo PyLaia'}")

    ## linhas do conjunto: id (nome do recorte sem extensão) -> linha do linhas.json
    itens = {os.path.splitext(l["ficheiro"])[0]: l for l in conjunto(args.conjunto)}
    with open(ids_path, encoding="utf-8") as fp:
        ids = [l.strip() for l in fp if l.strip()]
    print(f"-> {len(ids)} linhas do conjunto '{args.conjunto}'")

    ## 2. CONFIGURAÇÃO DO DECODE
    exe = comando("pylaia-htr-decode-ctc")
    avisos = []
    base = {"syms": SYMS, "img_list": ids_path, "img_dirs": [info["img_dirs"]]}
    pedidas = {
        "common": {"train_path": exp, "model_filename": "model", "experiment_dirname": "experiment",
                   "checkpoint": ckpt},
        "data": {"batch_size": args.batch, "color_mode": "L",
                 "num_workers": 0 if os.name == "nt" else 4},
        "decode": {
            ## converter a sequência de símbolos em texto: "A o s <space> s e i s" -> "Aos seis"
            "use_symbols": True, "convert_spaces": True, "input_space": "<space>",
            "output_space": " ", "join_string": "", "separator": " ",
            "print_line_confidence_scores": True,
        },
        "logging": {"filepath": os.path.join(exp, f"decode_{args.conjunto}.log"),
                    "overwrite": True, "to_stderr_level": "ERROR"},
        "trainer": {"gpus": args.gpus},
    }
    if not ckpt:
        del pedidas["common"]["checkpoint"]
    os.makedirs(RESULTS, exist_ok=True)
    cfg_path = os.path.join(exp, f"decode_{args.conjunto}.yaml")
    cfg = configuracao(exe, base, pedidas, cfg_path, avisos)
    com_confianca = bool(cfg.get("decode", {}).get("print_line_confidence_scores"))
    if avisos:
        print("\n⚠️ Avisos da configuração:")
        for a in avisos:
            print("   ", a)

    ## 3. DESCODIFICAR (a saída vai para o stdout: "<id> [<confiança>] <texto>")
    print(f"\n-> A descodificar ({cfg_path})...")
    monitor = MonitorGPU()
    monitor.start()
    t0 = time.time()
    r = subprocess.run([*exe, "--config", cfg_path], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    segundos = time.time() - t0
    monitor.parar.set()

    raw_path = os.path.join(RESULTS, f"pylaia_{args.conjunto}_raw.txt")
    with open(raw_path, "w", encoding="utf-8") as fp:
        fp.write(r.stdout)
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit(f"❌ pylaia-htr-decode-ctc falhou (código {r.returncode}). Ver {exp}\\decode_{args.conjunto}.log")

    ## só as linhas que começam por um id conhecido (o stdout pode ter outras mensagens)
    previsoes = ler_saida([l for l in r.stdout.splitlines() if l.split(" ", 1)[0] in itens], com_confianca)
    em_falta = [i for i in ids if i not in previsoes]
    if em_falta:
        print(f"⚠️ {len(em_falta)} linhas sem previsão (ex: {em_falta[:3]}). Ver {raw_path}")

    ## 4. GUARDAR NO MESMO FORMATO DO TROCR
    saida = predictions_path("pylaia", args.conjunto)
    with open(saida, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        w.writerow(["ficheiro", "previsto", "confianca"])
        for img_id in ids:
            if img_id in previsoes and img_id in itens:
                texto, conf = previsoes[img_id]
                w.writerow([itens[img_id]["ficheiro"], texto, "" if conf is None else f"{conf:.4f}"])

    ## 5. RESUMO
    pares = [(" ".join(itens[i]["texto"].split()), previsoes[i][0]) for i in ids if i in previsoes and i in itens]
    reais, previstos = [a for a, _ in pares], [b for _, b in pares]
    resumo = {"nome": args.nome, "conjunto": args.conjunto, "checkpoint": ckpt, "linhas": len(pares),
              "cer": taxa(reais, previstos), "wer": taxa(reais, previstos, por_palavra=True),
              "tempo_inferencia_s": round(segundos, 1),
              "ms_por_linha": round(segundos / max(1, len(pares)) * 1000),
              "memoria_gpu_max_mb": monitor.maximo}
    with open(os.path.join(exp, f"predict_{args.conjunto}.json"), "w", encoding="utf-8") as fp:
        json.dump(resumo, fp, ensure_ascii=False, indent=1)

    for real, prev in pares[:5]:
        print(f"  Real:     {real}\n  Previsto: {prev}\n")
    print("==========================================")
    print(f"📊 CER: {resumo['cer']:.2%}   WER: {resumo['wer']:.2%}   ({len(pares)} linhas)")
    print(f"⏱️  Inferência: {segundos:.1f}s ({resumo['ms_por_linha']} ms/linha, inclui carregar o modelo)")
    if monitor.maximo:
        print(f"Memória GPU máx: {monitor.maximo} MB")
    print("==========================================")
    print(f"-> Previsões em {saida}")
    print("-> Comparar com o TrOCR (env arquivoia):  python evaluation\\avaliar.py trocr pylaia")
