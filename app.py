"""Local HTTP API for chat and image generation."""

import argparse
import io

from flask import Flask, jsonify, request, send_file

from generation import Generation


def create_app(engine=None):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=1024 * 1024 + 64 * 1024)
    engine = engine if engine is not None else Generation()

    @app.get("/health/")
    def health():
        return jsonify(status="ok")


    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Gönderilen dosya veya metin çok büyük."), 413

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True)
        messages = payload.get("messages") if isinstance(payload, dict) else None
        if not isinstance(messages, list) or not 1 <= len(messages) <= 9 or len(messages) % 2 != 1:
            return jsonify(error="Geçerli bir sohbet mesajı gönder."), 400
        clean = []
        for index, message in enumerate(messages):
            role = "assistant" if index % 2 else "user"
            if not isinstance(message, dict) or message.get("role") != role:
                return jsonify(error="Sohbet sırası geçersiz."), 400
            content = message.get("content")
            if not isinstance(content, str) or not 1 <= len(content.strip()) <= 2000:
                return jsonify(error="Her mesaj 1–2000 karakter olmalı."), 400
            clean.append({"role": role, "content": content.strip()})
        try:
            return jsonify(reply=engine.reply(clean))
        except (OSError, RuntimeError, ValueError, ImportError):
            app.logger.exception("Chat generation failed")
            return jsonify(error="Sohbet modeli çalışmadı. Sunucu terminalini kontrol et."), 503

    @app.post("/api/image")
    def image():
        payload = request.get_json(silent=True)
        prompt = payload.get("prompt") if isinstance(payload, dict) else None
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1000:
            return jsonify(error="Görsel açıklaması 1–1000 karakter olmalı."), 400
        try:
            output = io.BytesIO()
            engine.render(prompt.strip()).save(output, "PNG")
            output.seek(0)
            return send_file(output, mimetype="image/png", max_age=0)
        except (OSError, RuntimeError, ValueError, ImportError):
            app.logger.exception("Image generation failed")
            return jsonify(error="Görsel üretilemedi. Sunucu terminalini kontrol et."), 503

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=5003, type=int)
    settings = parser.parse_args()
    create_app().run(host=settings.host, port=settings.port)
