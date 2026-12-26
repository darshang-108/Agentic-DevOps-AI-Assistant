"""Streamlit exercise using a local response fixture."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from requests import Response
from streamlit.testing.v1 import AppTest


def response(data):
    obj = Response()
    obj.status_code = 200
    obj._content = json.dumps(data).encode()
    return obj


class ChatTests(unittest.TestCase):
    def test_selection_citations_trace_and_history(self):
        health = response(
            {"index_loaded": True, "agent_model": "mistral", "retrieval": "hybrid"}
        )
        answer = response(
            {
                "answer": "Use CI. [1]",
                "sources": [{"id": 1, "source": "a.md", "chunk_id": 3}],
                "trace": [{"step": "verify", "supported": True}],
            }
        )
        path = Path(__file__).resolve().parents[1] / "llm" / "ui" / "app.py"
        with (
            patch("requests.get", return_value=health),
            patch("requests.post", return_value=answer) as post,
        ):
            app = AppTest.from_file(str(path), default_timeout=10).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.radio[0].value, "agentic")
            app.chat_input[0].set_value("How?").run()
            self.assertFalse(app.exception)
            self.assertEqual(post.call_args.kwargs["json"]["pipeline"], "agentic")
            self.assertIn("a.md", app.text[0].value)
            self.assertIn("passed", app.text[1].value)
            app.radio[0].set_value("classic").run()
            self.assertEqual(len(app.chat_message), 2)
            post.return_value = response({"answer": "Classic\n\nSources:\na.md\nb.md"})
            app.chat_input[0].set_value("Next?").run()
            self.assertFalse(app.exception)
            self.assertFalse(post.call_args.kwargs["json"]["include_trace"])
            self.assertEqual(post.call_args.kwargs["json"]["pipeline"], "classic")
            self.assertEqual([item.value for item in app.text][-2:], ["a.md", "b.md"])
            app.button[0].click().run()
            self.assertEqual(len(app.chat_message), 0)


if __name__ == "__main__":
    unittest.main()
