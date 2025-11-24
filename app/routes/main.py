# app/routes/main.py
from flask import Blueprint, render_template, current_app

main_bp = Blueprint("main", __name__)

@main_bp.route("/", methods=["GET"])
def index():
    current_app.logger.info("Initializing app via GET '/'")
    return render_template("index.html")

