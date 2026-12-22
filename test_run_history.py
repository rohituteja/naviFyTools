import configparser
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI

import app
import naviDJ
import run_history


class RunHistoryTests(unittest.TestCase):
    def test_append_feedback_and_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "history.json")
            for entry_id in ("one", "two"):
                run_history.append({"id": entry_id}, path, max_entries=2)
            entry = run_history.set_feedback("one", "more like this", path)
            self.assertEqual(entry["feedback"]["text"], "more like this")
            run_history.append({"id": "three"}, path, max_entries=2)
            self.assertEqual([e["id"] for e in run_history.read(path)], ["two", "three"])

    def test_default_history_keeps_every_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "history.json")
            for n in range(12):
                run_history.append({"id": str(n)}, path)
            self.assertEqual(len(run_history.read(path)), 12)

    def test_invalid_json_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            path.write_text("not json")
            self.assertEqual(run_history.read(str(path)), [])
            with self.assertRaises(json.JSONDecodeError):
                run_history.append({"id": "new"}, str(path))
            self.assertEqual(path.read_text(), "not json")

    def test_concurrent_appends_do_not_lose_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "history.json")
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(
                    lambda n: run_history.append({"id": str(n)}, path, max_entries=None),
                    range(20),
                ))
            self.assertEqual(len(run_history.read(path)), 20)

    def test_cli_run_records_cron_source_and_track_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "history.json")
            args = SimpleNamespace(
                run_source=None, run_id=None, playlist_name="Daily Mix",
                prompt="chill", min_songs=1, llm_mode=None, llm_model=None,
            )

            def fake_main(args):
                print("STAGE: Complete")
                print("PLAYLIST_JSON: " + json.dumps({
                    "playlist_name": "Daily Mix",
                    "tracks": [{"id": "song-1", "title": "Song"}],
                }))

            with patch.object(naviDJ, "configure_llm"), \
                    patch.object(naviDJ, "_main_impl", fake_main), \
                    patch.object(naviDJ, "_HISTORY_FILE", path):
                self.assertEqual(naviDJ._cli_main(args), 0)
            entries = run_history.read(path)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["source"], "cron")
            self.assertEqual(entries[0]["tracks"][0]["id"], "song-1")

    def test_web_source_is_not_duplicated_by_cli_logger(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "history.json")
            args = SimpleNamespace(
                run_source="web", run_id="task", playlist_name="mix", prompt="vibe",
                min_songs=1, llm_mode=None, llm_model=None,
            )
            with patch.object(naviDJ, "configure_llm"), \
                    patch.object(naviDJ, "_main_impl"), \
                    patch.object(naviDJ, "_HISTORY_FILE", path):
                naviDJ._cli_main(args)
            self.assertFalse(Path(path).exists())

    def test_web_run_uses_source_and_rejects_model_override(self):
        class InlineThread:
            def __init__(self, target):
                self.target = target

            def start(self):
                self.target()

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "history.json")
            process = Mock(stdout=StringIO(
                'PLAYLIST_JSON: {"playlist_name":"web mix","tracks":[{"id":"song-1","title":"Song"}]}\n'
            ))
            process.poll.return_value = 0
            secrets = configparser.ConfigParser(interpolation=None)
            secrets.read_dict({"llm": {
                "mode": "provider", "provider": "stinkyserver",
                "model": "qwen4-35b-a3b", "chunk_size": "200",
            }})
            with patch.object(app, "Thread", InlineThread), \
                    patch.object(app.subprocess, "Popen", return_value=process) as popen, \
                    patch.object(app, "read_secrets", return_value=secrets), \
                    patch.object(app, "LLM_CONFIG_FILE", str(Path(tmp) / "missing-llm.json")), \
                    patch.object(app, "HISTORY_FILE", path):
                client = app.app.test_client()
                rejected = client.post("/run_dj", json={"llm_model": "other"})
                self.assertEqual(rejected.status_code, 400)
                rejected_provider = client.post("/run_dj", json={"llm_provider": "ollama"})
                self.assertEqual(rejected_provider.status_code, 400)
                popen.assert_not_called()
                started = client.post("/run_dj", json={
                    "playlist_name": "web mix", "prompt": "vibe", "min_songs": "1",
                })
                task_id = started.get_json()["task_id"]
                app.output_queues.pop(task_id, None)
            entries = run_history.read(path)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["source"], "web")
            self.assertEqual(entries[0]["llm_mode"], "provider")
            self.assertEqual(entries[0]["llm_provider"], "stinkyserver")
            self.assertEqual(entries[0]["tracks"][0]["id"], "song-1")
            args = popen.call_args.args[0]
            self.assertIn("--run_source", args)
            self.assertNotIn("--llm_model", args)


class GenerationPinTests(unittest.TestCase):
    def test_config_pin_and_token_limits(self):
        config = configparser.ConfigParser(interpolation=None)
        config.read_dict({
            "llm": {
                "mode": "provider", "provider": "stinkyserver",
                "model": "qwen4-35b-a3b", "thinking_enabled": "off",
                "picker_max_tokens": "800", "metadata_max_tokens": "600",
            },
            "stinkyserver": {"base": "http://127.0.0.1:3530/v1"},
            "stinkyembed": {"base": "http://127.0.0.1:3537/v1"},
        })
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(naviDJ, "secrets", config), \
                patch.object(naviDJ, "LLM_CONFIG_FILE", str(Path(tmp) / "missing.json")), \
                patch.object(config, "read", return_value=[]), \
                patch.object(naviDJ, "OpenAI"), patch.object(naviDJ, "EmbeddingManager"):
            with self.assertRaises(ValueError):
                naviDJ.configure_llm(model="other-model")
            naviDJ.configure_llm()
            self.assertEqual(naviDJ.LLM_MODEL, "qwen4-35b-a3b")
            self.assertEqual(naviDJ.PICKER_MAX_TOKENS, 800)
            self.assertEqual(naviDJ.METADATA_MAX_TOKENS, 600)
            self.assertFalse(naviDJ.THINKING_ENABLED)
            config.remove_option("llm", "model")
            with self.assertRaises(ValueError):
                naviDJ.configure_llm()
            config.set("llm", "model", "qwen4-35b-a3b")
            config.remove_option("llm", "provider")
            with self.assertRaises(ValueError):
                naviDJ.configure_llm()

    def test_thinking_flag_is_top_level_on_wire(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "run", "object": "chat.completion", "created": 0,
                "model": "qwen4-35b-a3b",
                "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "{}"},
                }],
            })

        with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAI(
                api_key="local", base_url="http://local/v1", http_client=http_client,
            )
            with patch.object(naviDJ, "client", client), \
                    patch.object(naviDJ, "LLM_MODE", "provider"), \
                    patch.object(naviDJ, "LLM_MODEL", "qwen4-35b-a3b"), \
                    patch.object(naviDJ, "THINKING_ENABLED", False):
                self.assertEqual(naviDJ._llm_chat([{"role": "user", "content": "hi"}]), "{}")
        self.assertEqual(seen["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("extra_body", seen)

    def test_picker_prompt_has_unique_picks_and_configured_limit(self):
        song = {
            "id": "song-1", "title": "Song", "artist": "Artist",
            "album": "Album", "genres": [], "releaseYear": 2020, "starred": False,
        }
        with patch.object(naviDJ, "_llm_chat", return_value='{"picks": [1]}') as chat:
            result = naviDJ.generate_playlist_single_call("vibe", [song], 1)
        self.assertEqual(result[0]["id"], "song-1")
        messages = chat.call_args.args[0]
        self.assertIn("never repeat a number", messages[0]["content"])
        self.assertEqual(chat.call_args.kwargs["max_tokens"], naviDJ.PICKER_MAX_TOKENS)

    def test_web_config_saves_json_defaults_and_ini_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            secrets_path = Path(tmp) / "secrets.txt"
            secrets_path.write_text(
                "[llm]\nmode=provider\nprovider=stinkyserver\n"
                "model=qwen4-35b-a3b\nembedding_model=old\n"
                "embedding_provider=stinkyembed\n"
                "[stinkyserver]\nbase=http://old.invalid/v1\napi_key=old\n"
                "[ollama]\nbase=http://old-ollama.invalid\napi_key=keep\n"
                "[stinkyembed]\nbase=http://embed.invalid/v1\napi_key=embed\n"
            )
            llm_path = Path(tmp) / "llm_config.json"
            llm_path.write_text(json.dumps({
                "models": {"providers": {
                    "stinkyserver": {"baseUrl": "http://old.invalid/v1", "api": "openai-completions", "apiKey": "old"},
                    "ollama": {"baseUrl": "http://old-ollama.invalid", "api": "ollama", "apiKey": "keep"},
                }},
                "agents": {"defaults": {"model": {"primary": "stinkyserver/qwen4-35b-a3b"}}},
                "naviDJ": {"chunk_size": 200, "thinking_enabled": False},
            }))
            with patch.object(app, "SECRETS_FILE", str(secrets_path)), \
                    patch.object(app, "LLM_CONFIG_FILE", str(llm_path)):
                response = app.app.test_client().post("/update_config", json={
                    "llm": {
                        "provider": "ollama", "model": "llama3", "chunk_size": "123",
                        "thinking_enabled": "on", "embedding_model": "new",
                    },
                    "ollama": {
                        "base": "http://new-ollama.invalid", "api": "ollama", "api_key": "",
                        "embedding_model": "ollama-embed",
                    },
                })
                self.assertEqual(response.get_json()["status"], "success")
            saved = json.loads(llm_path.read_text())
            self.assertEqual(saved["agents"]["defaults"]["model"]["primary"], "ollama/llama3")
            self.assertEqual(saved["models"]["providers"]["ollama"]["baseUrl"], "http://new-ollama.invalid")
            self.assertEqual(saved["models"]["providers"]["ollama"]["apiKey"], "keep")
            self.assertEqual(saved["naviDJ"]["chunk_size"], 123)
            self.assertTrue(saved["naviDJ"]["thinking_enabled"])
            config = configparser.ConfigParser(interpolation=None)
            config.read(secrets_path)
            self.assertEqual(config.get("llm", "model"), "qwen4-35b-a3b")
            self.assertEqual(config.get("llm", "embedding_model"), "new")
            self.assertEqual(config.get("ollama", "embedding_model"), "ollama-embed")


if __name__ == "__main__":
    unittest.main()
