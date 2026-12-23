import configparser
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import naviDJ
import llm_config


def response(payload):
    result = Mock()
    result.json.return_value = payload
    result.raise_for_status.return_value = None
    return result


class LLMConfigTests(unittest.TestCase):
    def config(self):
        return {
            "models": {"providers": {
                "stinkyserver": {
                    "baseUrl": "http://router.invalid/v1", "api": "openai-completions",
                    "apiKey": "secret", "models": [{"id": "qwen"}],
                },
                "ollama": {
                    "baseUrl": "http://ollama.invalid:11434", "api": "ollama",
                    "apiKey": "", "models": [],
                },
            }},
            "agents": {"defaults": {"model": {"primary": "stinkyserver/qwen"}}},
            "naviDJ": {"chunk_size": 200, "thinking_enabled": False},
        }

    def test_example_wires_only_initial_generation_providers(self):
        example = json.loads((Path(__file__).parent / "llm_config.example.json").read_text())
        self.assertEqual(set(llm_config.provider_map(example)), {"stinkyserver", "ollama"})
        self.assertEqual(llm_config.selection(example), ("stinkyserver", "qwen4-35b-a3b"))

    def test_openai_compatible_discovery(self):
        with patch.object(llm_config.requests, "get", return_value=response({"data": [{"id": "one"}, {"id": "two"}]})) as get:
            models = llm_config.discover_models(self.config()["models"]["providers"]["stinkyserver"])
        self.assertEqual(models, ["one", "two"])
        self.assertEqual(get.call_args.args[0], "http://router.invalid/v1/models")
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer secret")

    def test_ollama_native_discovery(self):
        provider = self.config()["models"]["providers"]["ollama"]
        with patch.object(llm_config.requests, "get", return_value=response({"models": [{"name": "llama3"}]})) as get:
            models = llm_config.discover_models(provider)
        self.assertEqual(models, ["llama3"])
        self.assertEqual(get.call_args.args[0], "http://ollama.invalid:11434/api/tags")

    def test_saved_defaults_update_and_blank_key_preserves_secret(self):
        config = self.config()
        updated = llm_config.update_from_form(config, {
            "llm": {"provider": "stinkyserver", "model": "qwen", "chunk_size": "123", "thinking_enabled": "on"},
            "stinkyserver": {"base": "http://new.invalid/v1", "api_key": ""},
        })
        self.assertEqual(updated["agents"]["defaults"]["model"]["primary"], "stinkyserver/qwen")
        self.assertEqual(updated["models"]["providers"]["stinkyserver"]["baseUrl"], "http://new.invalid/v1")
        self.assertEqual(updated["models"]["providers"]["stinkyserver"]["apiKey"], "secret")
        self.assertEqual(updated["naviDJ"]["chunk_size"], 123)
        self.assertTrue(updated["naviDJ"]["thinking_enabled"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "llm.json"
            llm_config.write_config(updated, str(path))
            self.assertEqual(llm_config.load_config(str(path))["naviDJ"]["chunk_size"], 123)

    def test_provider_change_does_not_silently_keep_old_model(self):
        with self.assertRaises(ValueError):
            llm_config.update_from_form(self.config(), {"llm": {"provider": "ollama"}})

    def test_embedding_role_is_not_a_generation_provider(self):
        config = self.config()
        config["models"]["providers"]["stinkyembed"] = {"role": "embedding", "baseUrl": "http://embed"}
        self.assertNotIn("stinkyembed", llm_config.provider_map(config))

    def test_separate_provider_and_slash_model_are_preserved(self):
        config = {"naviDJ": {"provider": "stinkyserver", "model": "org/model"}}
        self.assertEqual(llm_config.selection(config), ("stinkyserver", "org/model"))

    def test_configure_json_keeps_stinkyembed_separate(self):
        ini = configparser.ConfigParser(interpolation=None)
        ini.read_dict({
            "llm": {
                "mode": "provider", "provider": "stinkyserver", "model": "old",
                "embedding_provider": "stinkyembed", "embedding_model": "stinkyembed",
            },
            "stinkyembed": {"base": "http://embed.invalid/v1", "api_key": "embed"},
        })
        config = self.config()
        config["agents"]["defaults"]["model"]["primary"] = "ollama/llama3"
        config["naviDJ"]["thinking_enabled"] = True
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "llm.json"
            path.write_text(json.dumps(config))
            with patch.object(naviDJ, "secrets", ini), \
                    patch.object(ini, "read", return_value=[]), \
                    patch.object(naviDJ, "LLM_CONFIG_FILE", str(path)), \
                    patch.object(naviDJ, "OpenAI"), patch.object(naviDJ, "EmbeddingManager") as embedding:
                naviDJ.configure_llm()
        self.assertEqual(naviDJ.LLM_PROVIDER, "ollama")
        self.assertEqual(naviDJ.LLM_API, "ollama")
        self.assertIsNone(naviDJ.client)
        self.assertTrue(naviDJ.THINKING_ENABLED)
        self.assertEqual(embedding.call_args.kwargs["base_url"], "http://embed.invalid/v1")
        self.assertEqual(embedding.call_args.kwargs["model_name"], "stinkyembed")

    def test_native_ollama_chat_payload(self):
        with patch.object(naviDJ.requests, "post", return_value=response({"message": {"content": "{}"}})) as post:
            with patch.multiple(
                naviDJ, LLM_API="ollama", LLM_BASE_URL="http://ollama.invalid:11434",
                LLM_MODEL="llama3", LLM_API_KEY="", THINKING_ENABLED=False,
            ):
                result = naviDJ._llm_chat([{"role": "user", "content": "hi"}], max_tokens=42)
        self.assertEqual(result, "{}")
        self.assertEqual(post.call_args.args[0], "http://ollama.invalid:11434/api/chat")
        payload = post.call_args.kwargs["json"]
        self.assertFalse(payload["think"])
        self.assertEqual(payload["options"], {"num_predict": 42})
        self.assertNotIn("response_format", payload)

    def test_self_improvement_defaults_and_form_round_trip(self):
        config = self.config()
        defaults = llm_config.public_self_improvement_defaults(config)
        self.assertTrue(defaults["follow_main"])
        self.assertEqual(defaults["provider"], "stinkyserver")
        self.assertEqual(defaults["thinking"], "on")

        updated = llm_config.update_from_form(config, {"llm": {
            "self_improvement_follow_main": "off",
            "self_improvement_provider": "ollama",
            "self_improvement_model": "llama3",
            "self_improvement_thinking": "off",
        }})
        self.assertEqual(updated["naviDJ"]["selfImprovement"]["model"], "ollama/llama3")
        self.assertEqual(updated["naviDJ"]["selfImprovement"]["thinking"], "off")
        self.assertEqual(updated["agents"]["defaults"]["model"]["primary"], "stinkyserver/qwen")
        self.assertFalse(updated["naviDJ"]["thinking_enabled"])
        defaults = llm_config.public_self_improvement_defaults(updated)
        self.assertFalse(defaults["follow_main"])
        self.assertEqual((defaults["provider"], defaults["model"]), ("ollama", "llama3"))

        llm_config.update_from_form(updated, {"llm": {
            "self_improvement_follow_main": "on", "self_improvement_thinking": "on",
        }})
        self.assertIsNone(updated["naviDJ"]["selfImprovement"]["model"])
        self.assertEqual(updated["agents"]["defaults"]["model"]["primary"], "stinkyserver/qwen")
        with self.assertRaises(ValueError):
            llm_config.update_from_form(updated, {"llm": {"self_improvement_thinking": "max"}})
        with self.assertRaises(ValueError):
            llm_config.update_from_form(updated, {"llm": {
                "self_improvement_provider": "missing", "self_improvement_model": "other",
            }})

    def test_invalid_self_improvement_defaults_do_not_break_dj_defaults(self):
        config = self.config()
        config["naviDJ"]["selfImprovement"] = {"model": "missing/model", "thinking": "on"}
        safe = llm_config.public_self_improvement_defaults(config)
        self.assertIn("error", safe)
        self.assertEqual(llm_config.public_defaults(config)["model"], "qwen")


if __name__ == "__main__":
    unittest.main()
