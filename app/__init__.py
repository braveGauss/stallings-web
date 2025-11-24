# app/__init__.py
import os
import logging
from flask import Flask

logger = logging.getLogger("stallings_app")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] [%(name)s]: %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def create_app():
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    IMAGES_ROOT = os.environ.get("IMAGES_ROOT", "/app/data/images")
    app.config["IMAGES_ROOT"] = IMAGES_ROOT
    os.makedirs(IMAGES_ROOT, exist_ok=True)

    # import and register blueprints
    from .routes.main import main_bp
    from .routes.search import search_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(search_bp)

    return app

