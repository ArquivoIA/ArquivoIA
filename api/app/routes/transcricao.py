from flask.views import MethodView
from flask_smorest import Blueprint, abort

from ..schemas.transcricao import PaginaUploadSchema, TranscricaoSchema
from ..services import transcricao_service

blp = Blueprint("transcricao", __name__, url_prefix="/transcricao",
                description="Transcrição automática (HTR) de páginas manuscritas")

EXTENSOES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _executar(ficheiro, modo):
    nome = (ficheiro.filename or "").lower()
    if not any(nome.endswith(e) for e in EXTENSOES):
        abort(400, message=f"formato não suportado: usa {', '.join(sorted(EXTENSOES))}")
    try:
        return transcricao_service.transcrever(ficheiro, modo)
    except RuntimeError as e:  ## modelos em falta, PyLaia não configurado, ...
        abort(503, message=str(e))


@blp.route("/trocr")
class TranscreverTrOCR(MethodView):
    @blp.arguments(PaginaUploadSchema, location="files")
    @blp.response(200, TranscricaoSchema)
    @blp.alt_response(400, description="formato de imagem não suportado")
    @blp.alt_response(503, description="modelos em falta ou PyLaia não configurado")
    def post(self, ficheiros):
        """Transcrever uma página só com o TrOCR (CER no teste: 13,5%)"""
        return _executar(ficheiros["imagem"], "trocr")


@blp.route("/combinado")
class TranscreverCombinado(MethodView):
    @blp.arguments(PaginaUploadSchema, location="files")
    @blp.response(200, TranscricaoSchema)
    @blp.alt_response(400, description="formato de imagem não suportado")
    @blp.alt_response(503, description="modelos em falta ou PyLaia não configurado")
    def post(self, ficheiros):
        """Transcrever uma página com o TrOCR + PyLaia combinados (CER no teste: 12,2%)"""
        return _executar(ficheiros["imagem"], "combinado")


@blp.route("/modelos")
class Modelos(MethodView):
    @blp.response(200)
    @blp.alt_response(503, description="modelos em falta")
    def get(self):
        """Modelos carregados: origem, pré-processamento, regras de combinação e métricas"""
        try:
            m = transcricao_service.manifest()
        except RuntimeError as e:
            abort(503, message=str(e))
        return {k: v for k, v in m.items() if k != "ficheiros"}
