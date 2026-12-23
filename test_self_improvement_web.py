import configparser
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app


def write_files(root):
    root = Path(root)
    secrets_path = root / "secrets.txt"
    secrets_path.write_text(
        "[llm]\nmode=provider\nprovider=stinkyserver\nmodel=qwen\n"
        "embedding_provider=stinkyembed\nembedding_model=stinkyembed\n"
        "[stinkyserver]\nbase=http://generation.invalid/v1\napi_key=generation-secret\n"
        "[stinkyserver-nano]\nbase=http://nano.invalid/v1\napi_key=nano-secret\n"
        "[stinkyembed]\nbase=http://embed.invalid/v1\napi_key=embed-secret\nrole=embedding\n"
        "[subsonic]\nbase_url=http://subsonic.invalid\nuser=user\npassword=subsonic-secret\n"
    )
    config_path = root / "llm.json"
    config_path.write_text(json.dumps({
        "models": {"providers": {
            "stinkyserver": {
                "baseUrl": "http://generation.invalid/v1", "api": "openai-completions",
                "apiKey": "generation-secret", "models": [{"id": "qwen"}],
            },
        }},
        "agents": {"defaults": {"model": {"primary": "stinkyserver/qwen"}}},
        "naviDJ": {"thinking_enabled": False, "selfImprovement": {"model": None, "thinking": "on"}},
    }))
    return secrets_path, config_path


class SelfImprovementWebTests(unittest.TestCase):
    def test_settings_hide_internal_sections_and_show_self_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            secrets_path, config_path = write_files(tmp)
            with patch.object(app, "SECRETS_FILE", str(secrets_path)), \
                    patch.object(app, "LLM_CONFIG_FILE", str(config_path)):
                response = app.app.test_client().get("/")
            html = response.get_data(as_text=True)
            self.assertEqual(response.status_code, 200)
            self.assertIn('id="selfImprovementProvider"', html)
            self.assertIn('name="llm.self_improvement_model"', html)
            self.assertIn('id="selfImprovementThinking"', html)
            self.assertIn('id="embeddingModelSelect"', html)
            self.assertIn('id="selfImprovementOverview"', html)
            self.assertNotIn("stinkyembed.base", html)
            self.assertNotIn("stinkyserver-nano.base", html)
            self.assertNotIn("generation-secret", html)
            self.assertNotIn("embed-secret", html)
            self.assertNotIn("nano-secret", html)

    def test_update_config_saves_self_settings_without_changing_dj_or_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            secrets_path, config_path = write_files(tmp)
            with patch.object(app, "SECRETS_FILE", str(secrets_path)), \
                    patch.object(app, "LLM_CONFIG_FILE", str(config_path)):
                client = app.app.test_client()
                response = client.post("/update_config", json={"llm": {
                    "self_improvement_follow_main": "off",
                    "self_improvement_provider": "stinkyserver",
                    "self_improvement_model": "qwen",
                    "self_improvement_thinking": "off",
                }})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.get_json()["status"], "success")
                saved = json.loads(config_path.read_text())
                self.assertEqual(saved["naviDJ"]["selfImprovement"]["model"], "stinkyserver/qwen")
                self.assertEqual(saved["naviDJ"]["selfImprovement"]["thinking"], "off")
                self.assertEqual(saved["agents"]["defaults"]["model"]["primary"], "stinkyserver/qwen")
                self.assertFalse(saved["naviDJ"]["thinking_enabled"])
                before = config_path.read_bytes()
                rejected = client.post("/update_config", json={"llm": {"self_improvement_thinking": "max"}})
                self.assertEqual(rejected.get_json()["status"], "error")
                self.assertEqual(config_path.read_bytes(), before)
                followed = client.post("/update_config", json={"llm": {
                    "self_improvement_follow_main": "on", "self_improvement_thinking": "on",
                }})
                self.assertEqual(followed.get_json()["status"], "success")
                saved = json.loads(config_path.read_text())
                self.assertIsNone(saved["naviDJ"]["selfImprovement"]["model"])
            ini = configparser.ConfigParser(interpolation=None)
            ini.read(secrets_path)
            self.assertEqual(ini.get("llm", "embedding_provider"), "stinkyembed")
            self.assertEqual(ini.get("llm", "embedding_model"), "stinkyembed")
            self.assertEqual(ini.get("stinkyembed", "base"), "http://embed.invalid/v1")

    def test_last_run_endpoint_is_safe_and_handles_missing_or_corrupt_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            last_run = Path(tmp) / "last-run.json"
            with patch.object(app, "LAST_RUN_FILE", str(last_run)):
                client = app.app.test_client()
                missing = client.get("/self_improvement/last_run")
                self.assertEqual(missing.status_code, 200)
                self.assertEqual(missing.get_json(), {"status": "no_runs"})
                report = {
                    "status": "ok", "model": "provider/model",
                    "thinking": {"requested": "on", "mode": "boolean", "enabled": True, "level": None},
                    "feedback_count": 1, "sources": ["run-1"], "applied": True,
                    "guidance": {"version": 1, "hash": "abc", "rules": [{"text": "do not expose"}]},
                    "diff": {"added": [{"text": "do not expose"}], "updated": [], "retired": [], "unchanged": []},
                }
                app.navidj_self_improve.write_last_run(last_run, report=report)
                response = client.get("/self_improvement/last_run")
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("do not expose", response.get_data(as_text=True))
                self.assertEqual(response.get_json()["diff"]["added"], 1)
                last_run.write_text("not json")
                corrupt = client.get("/self_improvement/last_run")
                self.assertEqual(corrupt.status_code, 500)
                self.assertEqual(corrupt.get_json()["status"], "error")


if __name__ == "__main__":
    unittest.main()
