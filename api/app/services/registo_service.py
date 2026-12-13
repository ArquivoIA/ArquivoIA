_registos = []  # por agora em memória; depois trocas por uma BD


def listar(tipo=None):
    return [r for r in _registos if tipo is None or r["tipo"] == tipo]


def criar(dados):
    registo = {"id": len(_registos) + 1, **dados}
    _registos.append(registo)
    return registo


def obter(registo_id):
    return next((r for r in _registos if r["id"] == registo_id), None)