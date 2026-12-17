import io
import unittest
from unittest.mock import Mock

from PIL import Image

from app import create_app


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.client = create_app(engine=self.engine).test_client()

    def test_health_leaves_models_idle(self):
        response = self.client.get("/health/")
        self.assertEqual((response.status_code, response.json), (200, {"status": "ok"}))
        self.assertEqual(self.engine.mock_calls, [])

    def test_chat_preserves_order_and_returns_reply(self):
        messages = [
            {"role": "user", "content": "Write a prompt."},
            {"role": "assistant", "content": "A quiet harbor."},
            {"role": "user", "content": "Add fog."},
        ]
        self.engine.reply.return_value = "A quiet harbor in fog."
        response = self.client.post("/api/chat", json={"messages": messages})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"reply": "A quiet harbor in fog."})
        self.engine.reply.assert_called_once_with(messages)

    def test_chat_rejects_invalid_messages_before_inference(self):
        for messages in ([], [{"role": "assistant", "content": "Hello"}],
                         [{"role": "user", "content": " "}]):
            with self.subTest(messages=messages):
                response = self.client.post("/api/chat", json={"messages": messages})
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.json)
        self.engine.reply.assert_not_called()

    def test_image_returns_decodable_png(self):
        with Image.new("RGB", (8, 5), "red") as image:
            self.engine.render.return_value = image
            response = self.client.post("/api/image", json={"prompt": " Red fox "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "image/png")
        with Image.open(io.BytesIO(response.data)) as png:
            png.load()
            self.assertEqual(png.format, "PNG")
            self.assertEqual(png.size, (8, 5))
        self.engine.render.assert_called_once_with("Red fox")

    def test_image_rejects_blank_or_missing_prompt(self):
        for payload in ({}, {"prompt": " "}, {"prompt": "x" * 1001}):
            with self.subTest(payload=payload):
                response = self.client.post("/api/image", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.json)
        self.engine.render.assert_not_called()

    def test_model_failure_reports_json_without_internal_details(self):
        for endpoint, method, payload in (
            ("/api/chat", "reply", {"messages": [{"role": "user", "content": "Hello"}]}),
            ("/api/image", "render", {"prompt": "Fox"}),
        ):
            with self.subTest(endpoint=endpoint), self.assertLogs("app", level="ERROR"):
                getattr(self.engine, method).side_effect = RuntimeError("internal failure")
                response = self.client.post(endpoint, json=payload)
                self.assertEqual(response.status_code, 503)
                self.assertIn("error", response.json)
                self.assertNotIn("internal failure", response.get_data(as_text=True))

    def test_api_rejects_get(self):
        for endpoint in ("/api/chat", "/api/image"):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(self.client.get(endpoint).status_code, 405)
        self.assertEqual(self.engine.mock_calls, [])
