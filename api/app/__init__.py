from flask import Flask, redirect
from .config import Config
from .extensions import api
from .routes.route import blp as registos_blp
from .routes.transcricao import blp as transcricao_blp


def create_app(config=Config):
    app = Flask(__name__)
    app.config.from_object(config)

    api.init_app(app)
    api.register_blueprint(registos_blp)
    api.register_blueprint(transcricao_blp)

    @app.after_request
    def cors(resp):  ## deixa o dashboard (dashboard/index.html) chamar a API a partir do browser
        resp.headers["Access-Control-Allow-Origin"] = app.config.get("CORS_ORIGEM", "*")
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return resp

    @app.get("/")
    def inicio():
        return redirect("/docs")  ## a página inicial abre o Swagger

    return app
