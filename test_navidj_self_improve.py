import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llm_client
import llm_config
import navidj_guidance
import navidj_self_improve as job
import run_history


class SelfImprovementTests(unittest.TestCase):
    def config(self):
        return {
            "models": {"providers": {
                "main": {
                    "baseUrl": "http://main.invalid/v1", "api": "openai-completions",
                    "apiKey": "test", "models": [{"id": "dj"}],
                },
                "other": {
                    "baseUrl": "http://other.invalid/v1", "api": "openai-completions",
                    "apiKey": "", "models": [{
                        "id": "self",
                        "compat": {
                            "supportedReasoningEfforts": ["none", "low", "high", "xhigh"],
                            "reasoningEffortMap": {"max": "xhigh", "off": "none", "low": "low"},
                        },
                    }],
                },
                "native": {
                    "baseUrl": "http://native.invalid", "api": "ollama", "apiKey": "",
                    "models": [{
                        "id": "llama",
                        "compat": {
                            "supportedReasoningEfforts": ["none", "low", "max"],
                            "reasoningEffortMap": {"max": "max", "off": "none"},
                        },
                    }],
                },
            }},
            "agents": {"defaults": {"model": {"primary": "main/dj"}}},
            "naviDJ": {"selfImprovement": {"model": "other/self", "thinking": "max"}},
        }

    def write_inputs(self, directory, config=None, history=None):
        root = Path(directory)
        config_path = root / "config.json"
        history_path = root / "history.json"
        guidance_path = root / "guidance.json"
        config_path.write_text(json.dumps(config or self.config()))
        history_path.write_text(json.dumps(history if history is not None else [{
            "id": "run-1", "prompt": "rock mix",
            "tracks": [{"title": "Song", "artist": "Artist"}],
            "feedback": {"text": "more jazz please", "at": "2026-12-23T01:00:00+00:00"},
        }]))
        return config_path, history_path, guidance_path

    def test_feedback_is_newest_bounded_and_hashed(self):
        history = [
            {"id": "done", "feedback": {"text": "same text", "at": "2026-01-01T00:00:00Z"}},
            {"id": "blank", "feedback": {"text": "  ", "at": "2026-01-05T00:00:00Z"}},
            {"id": "old", "prompt": "old prompt", "feedback": {"text": "  more   jazz ", "at": "2026-01-02T00:00:00Z"}},
            {"id": "new", "prompt": "new prompt", "tracks": [
                {"title": "Song", "artist": "Artist"}, "Raw label",
            ], "feedback": {"text": "new feedback", "at": "2026-01-03T00:00:00Z"}},
        ]
        processed = {"done": job.text_hash("same text")}
        items = job.collect_feedback(history, processed)
        self.assertEqual([item["id"] for item in items], ["new", "old"])
        self.assertEqual(items[0]["prompt"], "new prompt")
        self.assertEqual(items[0]["tracks"], ["Song — Artist", "Raw label"])
        self.assertEqual(items[1]["_hash"], job.text_hash("more jazz"))
        self.assertEqual([item["id"] for item in job.collect_feedback(history, processed, limit=1)], ["new"])

    def test_review_is_read_only_and_apply_marks_sources_processed(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path, history_path, guidance_path = self.write_inputs(tmp)
            history_before = history_path.read_bytes()
            last_run_path = Path(str(guidance_path) + ".last_run.json")
            response = '{"rules":[{"text":"prefer jazz","sources":["run-1"]}]}'
            with patch.object(job.llm_client, "chat", return_value=response) as chat:
                report = job.run("review", str(config_path), str(history_path), str(guidance_path))
                self.assertFalse(last_run_path.exists())
                self.assertFalse(report["applied"])
                self.assertFalse(guidance_path.exists())
                self.assertFalse(Path(str(history_path) + ".lock").exists())
                self.assertEqual(history_path.read_bytes(), history_before)
                self.assertEqual(report["model"], "other/self")
                self.assertEqual(report["thinking"]["level"], "xhigh")
                self.assertEqual(report["sources"], ["run-1"])
                self.assertEqual(report["diff"]["added"][0]["text"], "prefer jazz")
                self.assertEqual(chat.call_args.kwargs["thinking"]["level"], "xhigh")
                approval_hash = job.report_hash(report)
                with self.assertRaises(ValueError):
                    job.run("apply", str(config_path), str(history_path), str(guidance_path), approved_report_hash="0" * 64)
                self.assertFalse(guidance_path.exists())
                self.assertEqual(job.read_last_run(str(last_run_path))["status"], "error")

                applied = job.run(
                    "apply", str(config_path), str(history_path), str(guidance_path),
                    approved_report_hash=approval_hash,
                )
                self.assertTrue(applied["applied"])
                saved = json.loads(guidance_path.read_text())
                self.assertEqual(saved["guidance_version"], 1)
                self.assertEqual(saved["processed"]["run-1"], job.text_hash("more jazz please"))
                overview = job.read_last_run(str(last_run_path))
                self.assertEqual(overview["status"], "ok")
                self.assertEqual(overview["mode"], "apply")
                self.assertTrue(overview["applied"])
                self.assertEqual(overview["sources"], ["run-1"])
                self.assertEqual(overview["diff"]["added"], 1)
                self.assertNotIn("rules", overview)
                guidance_before = guidance_path.read_bytes()
                overview_before = last_run_path.read_bytes()
                chat.reset_mock()
                no_feedback = job.perform(str(config_path), str(history_path), str(guidance_path), apply=False)
                self.assertEqual(no_feedback["status"], "no_feedback")
                self.assertEqual(no_feedback["diff"]["added"], [])
                self.assertEqual(guidance_path.read_bytes(), guidance_before)
                self.assertEqual(last_run_path.read_bytes(), overview_before)
                chat.assert_not_called()

    def test_corrupt_guidance_falls_back_but_apply_does_not_replace_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path, history_path, guidance_path = self.write_inputs(tmp)
            guidance_path.write_text("not json")
            before = guidance_path.read_bytes()
            self.assertEqual(navidj_guidance.load_for_generation(str(guidance_path))["rules"], [])
            with patch.object(job.llm_client, "chat") as chat:
                with self.assertRaises(navidj_guidance.GuidanceError):
                    job.run("apply", str(config_path), str(history_path), str(guidance_path))
                chat.assert_not_called()
            self.assertEqual(guidance_path.read_bytes(), before)

    def test_guidance_provenance_and_detailed_diff(self):
        old = navidj_guidance.empty_state()
        old["guidance_version"] = 3
        old["rules"] = [{"id": "rule-old", "text": "prefer jazz", "sources": ["old-run", "older-run"]}]
        unchanged = navidj_guidance.apply_update(old, {"rules": [
            {"id": "rule-old", "text": "prefer jazz", "sources": ["old-run", "older-run"]},
        ]}, ["new-run"])
        self.assertFalse(unchanged["changed"])
        self.assertEqual(unchanged["diff"]["unchanged"], ["rule-old"])
        with self.assertRaises(navidj_guidance.GuidanceError):
            navidj_guidance.apply_update(old, {"rules": [
                {"id": "rule-old", "text": "prefer jazz", "sources": ["old-run"]},
            ]}, ["new-run"])
        with self.assertRaises(navidj_guidance.GuidanceError):
            navidj_guidance.apply_update(old, {"rules": [
                {"id": "rule-old", "text": "prefer more jazz", "sources": ["old-run"]},
            ]}, ["new-run"])
        with self.assertRaises(navidj_guidance.GuidanceError):
            navidj_guidance.apply_update(old, {"rules": [
                {"text": "prefer rock", "sources": ["old-run"]},
            ]}, ["new-run"])
        changed = navidj_guidance.apply_update(old, {"rules": [
            {"id": "rule-old", "text": "prefer more jazz", "sources": ["new-run"]},
        ]}, ["new-run"])
        self.assertEqual(changed["guidance_version"], 4)
        self.assertEqual(changed["diff"]["updated"][0]["before"]["text"], "prefer jazz")
        self.assertEqual(changed["diff"]["updated"][0]["after"]["text"], "prefer more jazz")
        retired = navidj_guidance.apply_update(old, {"rules": [], "retire": [
            {"id": "rule-old", "sources": ["new-run"]},
        ]}, ["new-run"])
        self.assertEqual(retired["diff"]["retired"][0]["id"], "rule-old")

    def test_model_selection_is_independent_and_explicit_invalid_fails(self):
        config = self.config()
        provider, model, _, explicit = llm_config.self_improvement_selection(config)
        self.assertEqual((provider, model, explicit), ("other", "self", True))
        self.assertEqual(config["agents"]["defaults"]["model"]["primary"], "main/dj")
        config["naviDJ"]["selfImprovement"] = {}
        self.assertEqual(llm_config.self_improvement_selection(config)[:2], ("main", "dj"))
        config["naviDJ"]["selfImprovement"] = {"model": "other/missing"}
        with self.assertRaises(ValueError):
            llm_config.self_improvement_selection(config)
        config["naviDJ"]["selfImprovement"] = {"model": {"primary": 4}}
        with self.assertRaises(ValueError):
            llm_config.self_improvement_selection(config)

    def test_thinking_capabilities_and_unsupported_levels(self):
        config = self.config()
        thinking = llm_config.resolve_self_thinking(config, "other", "self", "on")
        self.assertEqual((thinking["mode"], thinking["level"]), ("level", "xhigh"))
        disabled = llm_config.resolve_self_thinking(config, "other", "self", "off")
        self.assertFalse(disabled["enabled"])
        self.assertEqual(disabled["mode"], "boolean")
        with self.assertRaises(ValueError):
            llm_config.resolve_self_thinking(config, "other", "self", "unsupported")
        boolean = llm_config.resolve_self_thinking(config, "main", "dj", "on")
        self.assertEqual((boolean["mode"], boolean["enabled"]), ("boolean", True))
        with self.assertRaises(ValueError):
            llm_config.resolve_self_thinking(config, "main", "dj", "max")
        native = llm_config.resolve_self_thinking(config, "native", "llama", "on")
        self.assertEqual(native["mode"], "boolean")

    def test_thinking_wire_payloads(self):
        self.assertEqual(llm_client._thinking_payload(
            "ollama", {"mode": "boolean", "enabled": False}, {},
        ), {"think": False})
        with self.assertRaises(ValueError):
            llm_client._thinking_payload(
                "ollama", {"mode": "level", "enabled": True, "level": "max"}, {},
            )
        metadata = {"compat": {"thinkingFormat": "qwen-chat-template"}}
        payload = llm_client._thinking_payload(
            "openai-completions", {"mode": "level", "enabled": True, "level": "xhigh"}, metadata,
        )
        self.assertEqual(payload["extra_body"]["chat_template_kwargs"], {
            "enable_thinking": True, "reasoning_effort": "xhigh",
        })
        payload = llm_client._thinking_payload(
            "openai-completions", {"mode": "level", "enabled": True, "level": "xhigh"},
            {"params": {"extra_body": {"priority": -10}}},
        )
        self.assertEqual(payload["reasoning_effort"], "xhigh")
        self.assertEqual(payload["extra_body"], {"priority": -10})

    def test_picker_guidance_is_soft_and_explicit_request_follows(self):
        import naviDJ

        song = {"id": "song-1", "title": "Song", "artist": "Artist", "album": "Album", "genres": []}
        state = navidj_guidance.empty_state()
        state["rules"] = [{"id": "rule-1", "text": "prefer jazz", "sources": ["run-1"]}]
        with patch.object(naviDJ, "_llm_chat", return_value='{"picks":[1]}') as chat:
            naviDJ.generate_playlist_single_call(
                "jazz but no rock", [song], 1, explicit_artists=["Jazz"], mode="free", guidance=state,
            )
        content = chat.call_args.args[0][0]["content"]
        self.assertIn("soft suggestions only", content)
        self.assertIn("Explicit user requests and exclusions always override", content)
        self.assertLess(content.index("soft suggestions only"), content.index("user specifically requested"))
        self.assertIn("Vibe: jazz but no rock", chat.call_args.args[0][1]["content"])


if __name__ == "__main__":
    unittest.main()
