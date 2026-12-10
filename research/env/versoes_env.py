"""Mostra as versões instaladas das dependências de um env (env/<nome>.yaml) e gera o yaml
com as versões fixadas em env/lock/<nome>.yaml.

Uso (com o ambiente conda ativo, na pasta research/):
    conda activate arquivoia
    python env/versoes_env.py               # tabela com as versões do env ativo
    python env/versoes_env.py --yaml        # + escreve env/lock/arquivoia.yaml

    conda activate pylaia
    python env/versoes_env.py --yaml        # + escreve env/lock/pylaia.yaml

Para recriar um env com as versões fixadas:
    conda env create -f env/lock/pylaia.yaml

Só usa a biblioteca padrão (corre nos dois envs, Python 3.10 e 3.12).
"""

import argparse
import os
import re
import sys
from importlib import import_module, metadata
from pathlib import Path

PASTA = Path(__file__).resolve().parent
LOCK = PASTA / "lock"

# Nome no conda/pip -> (nome da distribuição Python, módulo para importar como alternativa)
ALIASES = {
    "pytorch": ("torch", "torch"),
    "opencv": ("opencv-python", "cv2"),
    "pillow": ("pillow", "PIL"),
    "pylaia": ("pylaia", "laia"),
}


def ler_yaml(path):
    """Lê o yaml do env sem precisar do PyYAML.
    Devolve (nome, canais, conda, pip): as listas de pip incluem as opções (ex: --extra-index-url)."""
    nome, canais, conda, pip = None, [], [], []
    secao = None
    for linha in path.read_text(encoding="utf-8").splitlines():
        if not linha.strip() or linha.strip().startswith("#"):
            continue
        if not linha.startswith(" "):
            chave, _, valor = linha.partition(":")
            secao = chave.strip()
            if secao == "name":
                nome = valor.strip()
            elif secao == "dependencies":
                secao = "conda"
            continue
        m = re.match(r"^(\s*)-\s*(.+?)\s*$", linha)
        if not m:
            continue
        indent, item = len(m.group(1)), m.group(2)
        if secao == "channels":
            canais.append(item)
        elif secao in ("conda", "pip"):
            if item == "pip:":
                secao = "pip"
                continue
            if secao == "pip" and indent <= 2:
                secao = "conda"
            (pip if secao == "pip" else conda).append(item)
    return nome, canais, conda, pip


def nome_base(spec):
    return re.split(r"[<>=!~\s\[]", spec, maxsplit=1)[0]


def versao_instalada(nome):
    if nome == "python":
        return ".".join(map(str, sys.version_info[:3]))
    dist, modulo = ALIASES.get(nome, (nome, nome.replace("-", "_")))
    for candidato in (dist, nome):
        try:
            return metadata.version(candidato)
        except metadata.PackageNotFoundError:
            pass
    try:
        return getattr(import_module(modulo), "__version__", None)
    except Exception:
        return None


def escrever_lock(path, nome, canais, resultados):
    """yaml igual ao original, mas com as versões instaladas fixadas."""
    linhas = [f"# Gerado por env/versoes_env.py a partir de env/{nome}.yaml",
              f"# Recriar:  conda env create -f env/lock/{nome}.yaml",
              f"name: {nome}", "channels:"] + [f"  - {c}" for c in canais] + ["dependencies:"]
    tem_pip = False
    for origem, n, spec, v in resultados:
        if origem == "conda":
            linhas.append(f"  - {n}={v}" if v else f"  - {spec}")
        tem_pip |= origem == "pip"
    if tem_pip:
        linhas += ["  - pip", "  - pip:"]
        for origem, n, spec, v in resultados:
            if origem == "pip":
                ## as opções (--extra-index-url ...) ficam como estão
                linhas.append(f"      - {spec}" if spec.startswith("-") or not v else f"      - {n}=={v}")
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", help="nome do env (env/<nome>.yaml). Por omissão: o env conda ativo")
    parser.add_argument("--yaml", action="store_true", help="escreve env/lock/<nome>.yaml com as versões fixadas")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows

    ativo = os.environ.get("CONDA_DEFAULT_ENV")
    nome = args.env or ativo
    disponiveis = sorted(p.stem for p in PASTA.glob("*.yaml"))
    if not nome or not (PASTA / f"{nome}.yaml").exists():
        raise SystemExit(f"Não sei que env usar (ativo: {ativo}). Usa --env com um destes: {disponiveis}")
    if ativo != nome:
        print(f"⚠️ O env ativo é '{ativo}', não '{nome}': as versões são as do Python em {sys.executable}\n")

    nome_yaml, canais, conda, pip = ler_yaml(PASTA / f"{nome}.yaml")
    nome = nome_yaml or nome
    resultados = []
    for origem, specs in (("conda", conda), ("pip", pip)):
        for spec in specs:
            n = nome_base(spec)
            if n == "pip":
                continue
            resultados.append((origem, n, spec, None if spec.startswith("-") else versao_instalada(n)))

    pacotes = [r for r in resultados if not r[2].startswith("-")]
    largura = max(len(n) for _, n, _, _ in pacotes)
    print(f"Env: {nome}   Python: {sys.executable}\n")
    print(f"{'pacote':<{largura}}  {'origem':<6}  versão")
    print("-" * (largura + 20))
    for origem, n, spec, v in pacotes:
        aviso = ""
        fixa = re.search(r"==\s*(\S+)", spec)
        if v and fixa and fixa.group(1) != v:
            aviso = f"   ⚠️ o yaml pede {fixa.group(1)}"
        print(f"{n:<{largura}}  {origem:<6}  {v or 'NÃO INSTALADO'}{aviso}")
    em_falta = sum(v is None for *_, v in pacotes)
    if em_falta:
        print(f"\n{em_falta} pacote(s) em falta — o env '{nome}' está ativo?")

    if args.yaml and ativo != nome:
        raise SystemExit(f"\n❌ Não escrevi o lock: ativa primeiro o env  (conda activate {nome})")
    if args.yaml:
        destino = LOCK / f"{nome}.yaml"
        escrever_lock(destino, nome, canais, resultados)
        print(f"\n-> {destino} (versões fixadas)")
        if em_falta:
            print("   (os pacotes em falta ficaram sem versão)")


if __name__ == "__main__":
    main()
