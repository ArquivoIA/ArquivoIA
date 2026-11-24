from flask import Flask
from .config import Config
from .extensions import api
from .routes.route import blp as registos_blp


def create_app(config=Config):
    app = Flask(__name__)
    app.config.from_object(config)

    api.init_app(app)
    api.register_blueprint(registos_blp)

    return app