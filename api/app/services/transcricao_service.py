"""Transcrição de uma página: o MESMO pipeline do treino (research/), para os modelos verem
recortes iguais aos que viram a treinar.

    imagem -> Kraken (linhas + polígonos) -> regras verticais do papel -> corpo / margens
           -> recorte com máscara -> TrOCR (e PyLaia, no modo combinado) -> JSON

Os modelos vêm da pasta exportada pelo research/exportar_modelos.py (Config.MODELOS_DIR) e só
são carregados no primeiro pedido.
"""
## no Windows, o OpenCV tem de ser carregado ANTES do torch/Kraken ("DLL load failed ... cv2")
import cv2  # noqa: F401

import json
import os
import subprocess
import sys
import tempfile
import threading
import time

from flask import current_app

_lock = threading.Lock()
_estado = {}


## ---------------------------------------------------------------- CARREGAR

def _cfg(nome):
    return current_app.config[nome]


def _research():
    """Põe o research/ no sys.path (pipeline/ e evaluation/ são importados de lá)."""
    r = os.path.abspath(_cfg("RESEARCH_DIR"))
    if not os.path.isdir(os.path.join(r, "pipeline")):
        raise RuntimeError(f"não encontrei o código do research em {r} (ARQUIVOIA_RESEARCH)")
    if r not in sys.path:
        sys.path.insert(0, r)


def _modelos_dir():
    d = os.path.abspath(_cfg("MODELOS_DIR"))
    if not os.path.exists(os.path.join(d, "manifest.json")):
        raise RuntimeError(f"não encontrei os modelos em {d}: descomprime lá o arquivoia-modelos.zip "
                           f"(research/exportar_modelos.py) ou define ARQUIVOIA_MODELOS")
    return d


def manifest():
    with open(os.path.join(_modelos_dir(), "manifest.json"), encoding="utf-8") as fp:
        return json.load(fp)


def _carregar():
    """Kraken + TrOCR (uma vez por processo)."""
    if _estado:
        return _estado
    _research()
    d = _modelos_dir()
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from pipeline import kraken_compat

    ## o Kraken lê o blla.pt da exportação (e não o do research/models)
    kraken_compat.MODELO_PT = os.path.join(d, "segmentacao", "blla.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pasta = os.path.join(d, "trocr")
    _estado.update(
        torch=torch, device=device, segmentar=kraken_compat.segmentar,
        processor=TrOCRProcessor.from_pretrained(pasta),
        model=VisionEncoderDecoderModel.from_pretrained(pasta).to(device).eval(),
    )
    return _estado


## ---------------------------------------------------------------- SEGMENTAR

def segmentar(caminho):
    """Linhas da página, já recortadas como no treino (pipeline/segmentation.py).
    Devolve [{"tipo": "corpo"|"margem_esq"|"margem_dir", "linha": i, "caixa": [...], "imagem": PIL}]."""
    from PIL import Image
    from pipeline.segmentation import (Caixa, bbox, cor_do_papel, recortar, regras_verticais,
                                       filtrar_regras, dividir_nas_regras, limpar_ruido, separar_colunas)
    e = _carregar()
    img = Image.open(caminho).convert("RGB")
    caixas = [Caixa(bbox(l.boundary), [[tuple(map(float, p)) for p in l.boundary]])
              for l in e["segmentar"](img).lines if l.boundary]

    ## linhas verticais do papel (separam a margem do corpo); só contam se alguma linha as atravessar
    regras = filtrar_regras(caixas, regras_verticais(caminho))
    _, n_div = dividir_nas_regras(limpar_ruido(caixas), regras)
    if not n_div:
        regras = []

    corpo, esq, dir_, cortar = separar_colunas(caixas, regras)
    fundo = cor_do_papel(img)
    out = []
    for tipo, cs, f in (("corpo", corpo, cortar), ("margem_esq", esq, None), ("margem_dir", dir_, None)):
        for i, c in enumerate(cs):
            c = f(c) if f else c
            out.append({"tipo": tipo, "linha": i, "caixa": [round(v) for v in c[:4]],
                        "imagem": recortar(img, c, fundo, mascara=True)})
    return out


## ---------------------------------------------------------------- TrOCR

## linhas lidas de uma vez (todas as imagens têm o mesmo tamanho: 384x384). Mais = mais rápido
## mas mais memória (no Docker do Mac, com 4 GB, 8 já não cabe)
LOTE_TROCR = int(os.environ.get("ARQUIVOIA_LOTE_TROCR", "4"))


def ler_trocr(imagens):
    """[(texto, confiança)] de uma lista de recortes: a mesma geração (greedy) e a mesma
    confiança do research/train/trocr/predict.py, mas em lotes e com use_cache=True (o
    generation_config do modelo treinado tem use_cache=false, o que torna a geração muito lenta;
    o resultado é o mesmo)."""
    e = _carregar()
    torch, processor, model = e["torch"], e["processor"], e["model"]
    eos = model.generation_config.eos_token_id
    out_final = []
    with torch.no_grad():
        for k in range(0, len(imagens), LOTE_TROCR):
            lote = imagens[k:k + LOTE_TROCR]
            pv = processor(images=lote, return_tensors="pt").pixel_values.to(e["device"])
            out = model.generate(pv, max_new_tokens=128, use_cache=True, output_scores=True,
                                 return_dict_in_generate=True)
            textos = processor.batch_decode(out.sequences, skip_special_tokens=True)
            if not out.scores:
                out_final += [(t, 0.0) for t in textos]
                continue
            ## log-prob do token escolhido em cada passo, um passo de cada vez (não junta os
            ## scores todos num tensor lote x passos x vocabulário: isso gasta muita memória)
            tokens = out.sequences[:, -len(out.scores):]                   # tokens gerados
            logp = torch.stack([torch.log_softmax(sc.float(), dim=-1).gather(1, tokens[:, i:i + 1]).squeeze(1)
                                for i, sc in enumerate(out.scores)], dim=1)  # (lote, passos)
            for r, t in enumerate(textos):
                ## só os passos até ao fim da frase (eos) desta linha: depois vem enchimento
                fim = (tokens[r] == eos).nonzero()
                n = int(fim[0]) + 1 if len(fim) else tokens.shape[1]
                lp = logp[r, :n]
                lp = lp[torch.isfinite(lp)]
                out_final.append((t, float(torch.exp(lp.mean())) if len(lp) else 0.0))
    return out_final


## ---------------------------------------------------------------- PyLaia (outro processo)

def ler_pylaia(linhas, trabalho):
    """Corre o research/train/pylaia/ler_linhas.py no python do env pylaia.
    Devolve {índice da linha: (texto, confiança)}."""
    py = _cfg("PYLAIA_PYTHON")
    if not py or not os.path.exists(py):
        raise RuntimeError("o modo combinado precisa do PyLaia: define ARQUIVOIA_PYLAIA_PYTHON com o "
                           "python.exe do env pylaia (ex: ...\\anaconda3\\envs\\pylaia\\python.exe)")
    d = _modelos_dir()
    altura = (manifest().get("preprocessamento", {}).get("pylaia") or {}).get("altura")
    if not altura:
        raise RuntimeError("o manifest.json não tem a altura do PyLaia: volta a correr o exportar_modelos.py")
    pasta = os.path.join(trabalho, "linhas")
    os.makedirs(pasta, exist_ok=True)
    for k, l in enumerate(linhas):
        l["imagem"].save(os.path.join(pasta, f"l{k:04d}.png"))
    saida = os.path.join(trabalho, "pylaia.json")
    script = os.path.join(os.path.abspath(_cfg("RESEARCH_DIR")), "train", "pylaia", "ler_linhas.py")
    ## os comandos pylaia-htr-* estão ao lado do python (Linux: bin/) ou em Scripts\ (conda no Windows)
    pasta_py = os.path.dirname(os.path.abspath(py))
    caminhos = [pasta_py, os.path.join(pasta_py, "Scripts"), os.environ.get("PATH", "")]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PATH=os.pathsep.join(caminhos))
    r = subprocess.run([py, script, "--modelo", os.path.join(d, "pylaia"), "--altura", str(altura),
                        "--imagens", pasta, "--saida", saida],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        raise RuntimeError(f"o PyLaia falhou (código {r.returncode}): {r.stderr.strip()[-1500:]}")
    with open(saida, encoding="utf-8") as fp:
        prev = json.load(fp)
    return {k: (prev.get(f"l{k:04d}", {}).get("texto", ""), prev.get(f"l{k:04d}", {}).get("confianca"))
            for k in range(len(linhas))}


def _combinacao():
    """Regras escolhidas pelo research/evaluation/pos_correcao.py (combinacao.json da exportação)."""
    if "combinacao" not in _estado:
        path = os.path.join(_modelos_dir(), "combinacao.json")
        if not os.path.exists(path):
            raise RuntimeError("falta o combinacao.json nos modelos: corre o evaluation/pos_correcao.py "
                               "e volta a exportar")
        with open(path, encoding="utf-8") as fp:
            c = json.load(fp)
        from collections import Counter
        from evaluation.pos_correcao import Corretor
        lex = Counter(c.get("lexico") or {})
        _estado["combinacao"] = (c, lex, Corretor(lex))
    return _estado["combinacao"]


## ---------------------------------------------------------------- PÁGINA

def transcrever(ficheiro, modo="trocr"):
    """`ficheiro`: o FileStorage do upload. modo: "trocr" ou "combinado"."""
    limiar = _cfg("LIMIAR_REVISAO")
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="arquivoia_") as trabalho:
        ext = os.path.splitext(ficheiro.filename or "")[1].lower() or ".jpg"
        caminho = os.path.join(trabalho, "pagina" + ext)
        ficheiro.save(caminho)

        with _lock:  ## um pedido de cada vez no modelo (GPU/memória)
            _carregar()
            from evaluation.avaliar import normalizar
            linhas = segmentar(caminho)
            for l, (t, c) in zip(linhas, ler_trocr([l["imagem"] for l in linhas])):
                l["trocr"], l["ct"] = normalizar(t), c

        if modo == "combinado" and linhas:
            pl = ler_pylaia(linhas, trabalho)
            from evaluation.pos_correcao import escolher, fundir, chave
            c, lex, corretor = _combinacao()
            for k, l in enumerate(linhas):
                t, conf = pl[k]
                l["pylaia"], l["cp"] = normalizar(t), float(conf or 0)
                r = {"trocr": l["trocr"], "pylaia": l["pylaia"], "ct": l["ct"], "cp": l["cp"]}
                origem = escolher(r, c.get("razao"), c.get("conf"))
                outra = "pylaia" if origem == "trocr" else "trocr"
                texto = r[origem]
                if c.get("fusao") and r[outra]:
                    texto = fundir(texto, r[outra], lex)
                if c.get("lexico_freq_min") is not None:
                    conf_set = {chave(w) for w in r[outra].split()} if c.get("lexico_so_confirmado") else None
                    texto = corretor.corrigir(texto, c["lexico_freq_min"], conf_set)
                l["texto"], l["origem"] = texto, origem
                l["confianca"] = l["ct"] if origem == "trocr" else l["cp"]
        else:
            for l in linhas:
                l["texto"], l["confianca"], l["origem"] = l["trocr"], l["ct"], "trocr"

    saida = []
    for l in linhas:
        item = {"tipo": l["tipo"], "linha": l["linha"], "texto": l["texto"],
                "confianca": round(l["confianca"], 4), "rever": l["confianca"] < limiar, "caixa": l["caixa"]}
        if modo == "combinado":
            item.update(origem=l["origem"], trocr=l["trocr"], pylaia=l.get("pylaia", ""))
        saida.append(item)
    corpo = [l for l in saida if l["tipo"] == "corpo"]
    return {
        "modo": modo,
        "n_linhas": len(saida),
        "n_rever": sum(l["rever"] for l in saida),
        "texto_corpo": "\n".join(l["texto"] for l in corpo),
        "linhas": saida,
        "segundos": round(time.time() - t0, 2),
    }
