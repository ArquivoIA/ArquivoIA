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

    @app.get("/")
    def inicio():
        return redirect("/docs")  ## a página inicial abre o Swagger

    return app
