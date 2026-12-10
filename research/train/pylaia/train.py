# Cria e treina um modelo PyLaia (CNN + BLSTM + CTC) com os dados do prepare_dataset.py.
# (env pylaia, Python 3.10)
#
# Uso, na pasta research/ (Anaconda Prompt):
#   conda activate pylaia
#   python train\pylaia\prepare_dataset.py --altura 64
#   python train\pylaia\train.py                         (experiência "base", 1 GPU)
#   python train\pylaia\train.py --nome lr1e3 --lr 0.001
#   python train\pylaia\train.py --continuar             (retoma do último checkpoint)
#   python train\pylaia\train.py --recriar               (apaga a experiência e começa de novo)
#
# Cada experiência fica em models/pylaia/<nome>/:
#   create_model.yaml, train.yaml   configuração COMPLETA usada (para reproduzir)
#   model                           arquitetura criada pelo pylaia-htr-create-model
#   experiment/                     checkpoints (*.ckpt) e métricas por época (metrics.csv)
#   *.log                           logs do PyLaia
#   resumo.json                     melhor CER de validação, época, tempo de treino, memória GPU
#
# O script passa as opções ao PyLaia por ficheiros de configuração (--config). Antes, pergunta ao
# PyLaia a configuração por omissão (--print_config) e só aplica as opções que esta versão
# conhece: as outras são ignoradas com um aviso, em vez de o treino falhar.
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import yaml  # vem com o pylaia (jsonargparse)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline.paths import PYLAIA_DATA, PYLAIA_MODEL, ler_json

INFO = os.path.join(PYLAIA_DATA, "info.json")
SYMS = os.path.join(PYLAIA_DATA, "syms.txt")
TRAIN_TXT = os.path.join(PYLAIA_DATA, "train.txt")
VAL_TXT = os.path.join(PYLAIA_DATA, "val.txt")


## ---------------------------------------------------------------- CONFIGURAÇÃO

def arquitetura(args, altura):
    """Opções do pylaia-htr-create-model. CNN de 4 camadas (3 poolings 2x2: a largura da
    imagem fica a 1/8 -> nº máximo de símbolos por linha) + BLSTM."""
    return {
        "fixed_input_height": altura,
        "adaptive_pooling": "avgpool-16",
        "save_model": True,
        "crnn": {
            "num_input_channels": 1,  ## imagens em tons de cinzento
            "cnn_num_features": [16, 32, 48, 64],
            "cnn_kernel_size": [3, 3, 3, 3],
            "cnn_stride": [1, 1, 1, 1],
            "cnn_dilation": [1, 1, 1, 1],
            "cnn_activation": ["LeakyReLU"] * 4,
            "cnn_poolsize": [2, 2, 2, 0],
            "cnn_dropout": [0, 0, 0.2, 0.2],
            "cnn_batchnorm": [True] * 4,
            "rnn_type": "LSTM",
            "rnn_layers": args.rnn_layers,
            "rnn_units": args.rnn_units,
            "rnn_dropout": 0.5,
            "lin_dropout": 0.5,
            "use_masks": True,
        },
    }


def treino(args):
    """Opções do pylaia-htr-train-ctc."""
    return {
        "common": {"experiment_dirname": "experiment", "monitor": "va_cer"},
        "data": {"batch_size": args.batch, "color_mode": "L",
                 ## leitura das imagens + augmentation em paralelo no CPU. 0 = tudo no processo
                 ## principal (mais seguro no Windows, mas a GPU fica à espera do CPU)
                 "num_workers": args.workers},
        "optimizer": {"name": "RMSProp", "learning_rate": args.lr},
        "scheduler": {"active": True, "monitor": "va_cer"},
        "train": {"augment_training": not args.sem_augment,
                  "early_stopping_patience": args.paciencia,
                  "resume": args.continuar},
        "trainer": {"gpus": args.gpus, "max_epochs": args.epocas},
    }


def comum(exp, log):
    """O create-model e o train-ctc usam a MESMA pasta: o treino lê o modelo criado."""
    return {
        "common": {"train_path": exp, "model_filename": "model"},
        "logging": {"filepath": os.path.join(exp, log), "overwrite": True, "to_stderr_level": "INFO"},
    }


def juntar(a, b):
    """a + b (b tem prioridade), recursivo nos dicionários."""
    out = dict(a)
    for k, v in b.items():
        out[k] = juntar(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def aplicar(defaults, pedidas, avisos, prefixo=""):
    """Aplica as opções `pedidas` sobre a configuração por omissão do PyLaia, ignorando
    (com aviso) as que esta versão do PyLaia não tem."""
    out = dict(defaults)
    for k, v in pedidas.items():
        nome = prefixo + k
        if k not in defaults:
            avisos.append(f"opção '{nome}' não existe nesta versão do PyLaia: ignorada")
        elif isinstance(v, dict) and isinstance(defaults[k], dict):
            out[k] = aplicar(defaults[k], v, avisos, nome + ".")
        else:
            out[k] = v
    return out


def comando(nome):
    """Lista para o subprocess: corre o comando do PyLaia através do laia_cli.py
    (corrige o erro do `pip freeze` no Windows: InvalidRequirement ... absl-py==x.y.z)."""
    if not shutil.which(nome):
        raise SystemExit(f"❌ Não encontrei o comando '{nome}'. Ativaste o env pylaia?  conda activate pylaia")
    ## Herdado pelos processos do PyLaia:
    ## - UTF-8: no Windows o Python lê os ficheiros em cp1252 e os acentos do syms.txt e das
    ##   tabelas de texto estragam-se ("Could not find "Ã" in the symbols table")
    ## - esconder o aviso inofensivo do torchaudio, que aparece centenas de vezes
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONWARNINGS"] = "ignore:No audio backend is available:UserWarning"
    return [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "laia_cli.py"), nome]


def escrever_yaml(path, cfg):
    with open(path, "w", encoding="utf-8") as fp:
        yaml.safe_dump(cfg, fp, allow_unicode=True, sort_keys=False)


def configuracao(exe, base, pedidas, path, avisos):
    """Escreve em `path` a configuração completa: a do PyLaia por omissão + as nossas opções."""
    escrever_yaml(path, base)  ## só os argumentos obrigatórios
    r = subprocess.run([*exe, "--config", path, "--print_config"], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    try:
        defaults = yaml.safe_load(r.stdout) if r.returncode == 0 else None
    except yaml.YAMLError:
        defaults = None
    if not isinstance(defaults, dict):
        avisos.append(f"não consegui ler a configuração por omissão de {exe[-1]} "
                      f"(--print_config): as opções vão sem verificação.\n      {r.stderr.strip()[-300:]}")
        cfg = juntar(base, pedidas)
    else:
        cfg = aplicar(defaults, pedidas, avisos)
    escrever_yaml(path, cfg)
    return cfg


## ---------------------------------------------------------------- MEMÓRIA GPU

class MonitorGPU(threading.Thread):
    """Regista o máximo de memória usada em cada GPU (nvidia-smi, de 5 em 5 s)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.maximo, self.parar = {}, threading.Event()

    def run(self):
        if not shutil.which("nvidia-smi"):
            return
        while not self.parar.is_set():
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                                    "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10)
                for linha in r.stdout.strip().splitlines():
                    i, mb = [x.strip() for x in linha.split(",")]
                    self.maximo[f"gpu{i}"] = max(self.maximo.get(f"gpu{i}", 0), int(mb))
            except Exception:
                pass
            self.parar.wait(5)


## ---------------------------------------------------------------- RESULTADOS

def melhor_epoca(exp):
    """Lê o(s) metrics.csv da experiência e devolve (melhor va_cer, época, va_wer, nº de épocas)."""
    linhas = []
    for raiz, _, ficheiros in os.walk(exp):
        if "metrics.csv" in ficheiros:
            with open(os.path.join(raiz, "metrics.csv"), encoding="utf-8") as fp:
                linhas += [r for r in csv.DictReader(fp) if r.get("va_cer")]
    if not linhas:
        return None
    melhor = min(linhas, key=lambda r: float(r["va_cer"]))
    epocas = {r.get("epoch") for r in linhas}
    return {"va_cer": float(melhor["va_cer"]), "epoca": melhor.get("epoch"),
            "va_wer": float(melhor["va_wer"]) if melhor.get("va_wer") else None,
            "epocas_treinadas": len(epocas)}


def checkpoints(exp):
    return sorted(os.path.relpath(os.path.join(r, f), exp)
                  for r, _, fs in os.walk(exp) for f in fs if f.endswith(".ckpt"))


## ---------------------------------------------------------------- MAIN

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Cria e treina um modelo PyLaia.")
    p.add_argument("--nome", default="base", help="nome da experiência (pasta em models/pylaia/)")
    p.add_argument("--gpus", type=int, default=1, help="nº de GPUs (testar primeiro com 1)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--epocas", type=int, default=300, help="máximo de épocas")
    p.add_argument("--paciencia", type=int, default=30, help="early stopping: épocas sem melhorar o va_cer")
    p.add_argument("--rnn-units", type=int, default=256)
    p.add_argument("--rnn-layers", type=int, default=3)
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4,
                   help="processos para carregar as imagens (no Windows por omissão 0; experimenta 4 ou 8)")
    p.add_argument("--sem-augment", action="store_true", help="desliga a augmentation do PyLaia (distorções)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--continuar", action="store_true", help="retoma o treino do último checkpoint")
    g.add_argument("--recriar", action="store_true", help="apaga a experiência e começa de novo")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows

    ## 1. DADOS PREPARADOS?
    for f in (INFO, SYMS, TRAIN_TXT, VAL_TXT):
        if not os.path.exists(f):
            raise SystemExit(f"❌ Falta {f}. Corre primeiro:  python train\\pylaia\\prepare_dataset.py")
    info = ler_json(INFO)
    altura, img_dirs = info["altura"], [info["img_dirs"]]
    print(f"-> Dados: {info['linhas']} linhas, {info['n_simbolos']} símbolos, imagens com {altura}px de altura")

    ## 2. PASTA DA EXPERIÊNCIA
    exp = os.path.join(PYLAIA_MODEL, args.nome)
    if args.recriar and os.path.isdir(exp):
        print(f"-> A apagar a experiência anterior: {exp}")
        shutil.rmtree(exp)
    if checkpoints(exp) and not args.continuar:
        raise SystemExit(f"❌ {exp} já tem checkpoints. Usa --continuar para retomar, "
                         f"--recriar para começar de novo, ou outro --nome.")
    os.makedirs(exp, exist_ok=True)

    if args.gpus > 1:
        print("⚠️ Mais de 1 GPU: no Windows o treino distribuído (DDP) não usa NCCL e pode falhar.\n"
              "   Confirma primeiro que o treino corre com --gpus 1.")

    avisos = []

    ## 3. CRIAR O MODELO (só se ainda não existir)
    modelo = os.path.join(exp, "model")
    if os.path.exists(modelo) and args.continuar:
        print(f"-> Modelo já criado: {modelo}")
    else:
        exe = comando("pylaia-htr-create-model")
        cfg_path = os.path.join(exp, "create_model.yaml")
        configuracao(exe, {"syms": SYMS}, juntar(comum(exp, "create_model.log"), arquitetura(args, altura)),
                     cfg_path, avisos)
        print(f"\n-> A criar o modelo ({cfg_path})")
        r = subprocess.run([*exe, "--config", cfg_path])
        if r.returncode != 0 or not os.path.exists(modelo):
            raise SystemExit(f"❌ pylaia-htr-create-model falhou (código {r.returncode}). Ver {exp}\\create_model.log")

    ## 4. TREINAR
    exe = comando("pylaia-htr-train-ctc")
    cfg_path = os.path.join(exp, "train.yaml")
    base = {"syms": SYMS, "img_dirs": img_dirs, "tr_txt_table": TRAIN_TXT, "va_txt_table": VAL_TXT}
    configuracao(exe, base, juntar(comum(exp, "train.log"), treino(args)), cfg_path, avisos)

    if avisos:
        print("\n⚠️ Avisos da configuração:")
        for a in avisos:
            print("   ", a)

    print(f"\n-> A treinar ({cfg_path}). Ctrl+C para parar; depois retoma com --continuar.\n")
    monitor = MonitorGPU()
    monitor.start()
    t0 = time.time()
    try:
        r = subprocess.run([*exe, "--config", cfg_path])
        codigo = r.returncode
    except KeyboardInterrupt:
        codigo = "interrompido"
    segundos = time.time() - t0
    monitor.parar.set()

    ## 5. RESUMO
    melhor = melhor_epoca(exp)
    resumo = {
        "nome": args.nome, "codigo_saida": codigo, "altura": altura, "gpus": args.gpus,
        "tempo_treino_min": round(segundos / 60, 1),
        "memoria_gpu_max_mb": monitor.maximo,
        "melhor": melhor, "checkpoints": checkpoints(exp),
        "opcoes": vars(args), "dados": info["linhas"],
    }
    with open(os.path.join(exp, "resumo.json"), "w", encoding="utf-8") as fp:
        json.dump(resumo, fp, ensure_ascii=False, indent=1)

    print("\n==========================================")
    print(f"Experiência:  {exp}")
    print(f"Saída:        {codigo}  ({resumo['tempo_treino_min']} min)")
    if melhor:
        wer = f" | va_wer {melhor['va_wer']:.1%}" if melhor["va_wer"] is not None else ""
        print(f"Melhor va_cer {melhor['va_cer']:.1%}{wer}  (época {melhor['epoca']}, "
              f"{melhor['epocas_treinadas']} épocas treinadas)")
    else:
        print("Sem métricas de validação (metrics.csv) — ver o train.log")
    if monitor.maximo:
        print(f"Memória GPU máx: {monitor.maximo} MB")
    print(f"Checkpoints:  {len(resumo['checkpoints'])}  ({', '.join(resumo['checkpoints'][-3:])})")
    print("==========================================")
    if codigo != 0:
        sys.exit(1)
