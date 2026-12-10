# Corre um comando do PyLaia (pylaia-htr-create-model, -train-ctc, -decode-ctc) com uma correção
# para Windows. Usado pelo train.py e pelo predict.py; não precisas de o correr à mão.
#   python train/pylaia/laia_cli.py pylaia-htr-train-ctc --config ...
#
# Porquê: o laia.get_installed_versions() corre o `pip freeze` e separa as linhas com "\n".
# No Windows as linhas acabam em "\r\n", fica "absl-py==2.5.1\r" e o packaging recusa:
#   InvalidRequirement: Expected comma (within version specifier) ... absl-py==2.5.1
# Aqui substituímos essa função por uma que só lê as versões dos pacotes principais.
import sys
from importlib.metadata import PackageNotFoundError, entry_points, version


def versoes_instaladas():
    out = []
    for pacote in ("pylaia", "torch", "torchvision", "pytorch-lightning", "jsonargparse"):
        try:
            out.append(f"{pacote}=={version(pacote)}")
        except PackageNotFoundError:
            pass
    return out


def main():
    if len(sys.argv) < 2:
        raise SystemExit("uso: python laia_cli.py <comando-pylaia> [argumentos...]")
    nome = sys.argv[1]
    eps = [ep for ep in entry_points(group="console_scripts") if ep.name == nome]
    if not eps:
        raise SystemExit(f"❌ Não encontrei o comando '{nome}'. Ativaste o env pylaia?  conda activate pylaia")
    funcao = eps[0].load()  ## importa os módulos do laia

    ## trocar a função em todos os módulos do laia que a importaram (from laia import ...)
    for mod_nome, mod in list(sys.modules.items()):
        if (mod_nome == "laia" or mod_nome.startswith("laia.")) and hasattr(mod, "get_installed_versions"):
            mod.get_installed_versions = versoes_instaladas

    sys.argv = [nome] + sys.argv[2:]
    sys.exit(funcao())


if __name__ == "__main__":
    main()
