# Kraken em Windows, Mac e Linux.
#
# Problema: o Kraken depende do `coremltools`, que NÃO tem versão para Windows, por isso
# `pip install kraken` falha no Windows. O coremltools só serve para ler/gravar modelos no
# formato .mlmodel; a segmentação em si é PyTorch + numpy/scikit-image normais.
#
# Solução:
#   1. Converter UMA VEZ (num Mac/Linux, com o Kraken instalado normalmente) o modelo de
#      segmentação para um ficheiro PyTorch:      python pipeline/kraken_compat.py
#      -> cria research/models/blla.pt
#   2. No Windows, instalar o Kraken sem o coremltools (ver requirements-windows.txt).
#      Este módulo substitui o coremltools por um módulo vazio e carrega o modelo do blla.pt.
#
# Uso nos outros scripts:   from pipeline.kraken_compat import segmentar
#                           seg = segmentar(img)      # igual a blla.segment(img)
import os, sys, types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import BLLA as MODELO_PT  # research/models/blla.pt


def _falso_coremltools():
    """Regista um `coremltools` vazio, só para os `import` do Kraken não falharem.
    Não é preciso para segmentar: só seria usado para ler/gravar ficheiros .mlmodel."""
    def nao_disponivel(*a, **k):
        raise RuntimeError("coremltools não está instalado: usa o models/blla.pt (ver kraken_compat.py)")

    raiz = types.ModuleType("coremltools")
    models = types.ModuleType("coremltools.models")
    nn = types.ModuleType("coremltools.models.neural_network")
    proto = types.ModuleType("coremltools.proto")
    models.MLModel = nao_disponivel
    models.datatypes = types.SimpleNamespace(Array=nao_disponivel)
    nn.NeuralNetworkBuilder = nao_disponivel
    proto.NeuralNetwork_pb2 = types.SimpleNamespace(CustomLayerParams=nao_disponivel)
    raiz.models, models.neural_network, raiz.proto = models, nn, proto
    sys.modules.update({"coremltools": raiz, "coremltools.models": models,
                        "coremltools.models.neural_network": nn, "coremltools.proto": proto})


try:
    import coremltools  # noqa: F401  (existe em Mac/Linux)
    TEM_COREMLTOOLS = True
except ImportError:      # Windows
    TEM_COREMLTOOLS = False
    _falso_coremltools()

import torch
from kraken import blla
from kraken.lib import vgsl


def _modelo_original():
    from importlib import resources
    return vgsl.TorchVGSLModel.load_model(resources.files("kraken.blla").joinpath("blla.mlmodel"))


def exportar(destino=MODELO_PT):
    """Converte o modelo de segmentação do Kraken (.mlmodel) para um .pt que o Windows consegue ler."""
    m = _modelo_original()
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    torch.save({"spec": m.spec, "pesos": m.nn.state_dict(), "metadados": m.user_metadata}, destino)
    return destino


def carregar_modelo():
    """Usa o models/blla.pt se existir (o mesmo modelo em todos os sistemas); senão o .mlmodel do Kraken."""
    if os.path.exists(MODELO_PT):
        d = torch.load(MODELO_PT, map_location="cpu", weights_only=True)
        m = vgsl.TorchVGSLModel(d["spec"])
        m.nn.load_state_dict(d["pesos"])
        m.user_metadata = d["metadados"]
        m.eval()
        return m
    if not TEM_COREMLTOOLS:
        raise SystemExit(f"Falta {MODELO_PT}. Gera-o num Mac/Linux com:  python pipeline/kraken_compat.py")
    return _modelo_original()


_modelo = None


def segmentar(img, **kwargs):
    """Igual a kraken.blla.segment(img), mas funciona também no Windows. O modelo só é carregado uma vez."""
    global _modelo
    if _modelo is None:
        _modelo = carregar_modelo()
    return blla.segment(img, model=_modelo, **kwargs)


if __name__ == "__main__":
    if not TEM_COREMLTOOLS:
        raise SystemExit("Corre isto num Mac/Linux com o Kraken instalado normalmente (precisa do coremltools).")
    print("modelo guardado em", exportar())
