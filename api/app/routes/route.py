from flask.views import MethodView
from flask_smorest import Blueprint, abort

from ..schemas.registo import RegistoSchema, RegistoQuerySchema
from ..services import registo_service

blp = Blueprint("registos", __name__, url_prefix="/registos", description="Registos paroquiais")


@blp.route("/")
class Registos(MethodView):
    @blp.arguments(RegistoQuerySchema, location="query")
    @blp.response(200, RegistoSchema(many=True))
    def get(self, query):
        """Listar registos"""
        return registo_service.listar(query.get("tipo"))

    @blp.arguments(RegistoSchema)
    @blp.response(201, RegistoSchema)
    def post(self, dados):
        """Criar registo"""
        return registo_service.criar(dados)


@blp.route("/<int:registo_id>")
class RegistoPorId(MethodView):
    @blp.response(200, RegistoSchema)
    def get(self, registo_id):
        """Obter um registo"""
        registo = registo_service.obter(registo_id)
        if registo is None:
            abort(404, message="Registo não encontrado")
        return registo