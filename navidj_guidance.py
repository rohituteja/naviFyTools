"""Validated, provenance-aware naviDJ guidance state."""

import copy
import hashlib
import json
import os
import re
import sys
import tempfile


GUIDANCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "navidj_guidance.json")
SCHEMA_VERSION = 1
MAX_RULES = 8
MAX_RULE_CHARS = 300
MAX_GUIDANCE_CHARS = 1200
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class GuidanceError(ValueError):
    """Invalid guidance state or model-proposed update."""


def empty_state():
    return {"schema_version": SCHEMA_VERSION, "guidance_version": 0, "rules": [], "processed": {}}


def _validate_rules(rules):
    if not isinstance(rules, list) or len(rules) > MAX_RULES:
        raise GuidanceError("guidance rules must be a bounded list")
    seen_ids = set()
    total = 0
    for rule in rules:
        if not isinstance(rule, dict) or set(rule) != {"id", "text", "sources"}:
            raise GuidanceError("guidance rule must contain only id, text, and sources")
        rule_id = rule.get("id")
        text = rule.get("text")
        sources = rule.get("sources")
        if not isinstance(rule_id, str) or not _ID_RE.fullmatch(rule_id) or rule_id in seen_ids:
            raise GuidanceError("guidance rule ID is invalid or duplicated")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_RULE_CHARS:
            raise GuidanceError("guidance rule text is invalid or too long")
        if "\n" in text or "\r" in text:
            raise GuidanceError("guidance rule text must stay on one line")
        if not isinstance(sources, list) or not sources or any(not isinstance(source, str) or not source for source in sources):
            raise GuidanceError("guidance rule sources are invalid")
        seen_ids.add(rule_id)
        total += len(text)
    if total > MAX_GUIDANCE_CHARS:
        raise GuidanceError("guidance text is too large")


def validate_state(state):
    if not isinstance(state, dict) or state.get("schema_version") != SCHEMA_VERSION:
        raise GuidanceError("unsupported guidance schema")
    allowed = {
        "schema_version", "guidance_version", "rules", "processed",
        "updated_at", "last_processed_at", "model", "thinking",
    }
    if set(state) - allowed:
        raise GuidanceError("guidance state contains unknown fields")
    for key in ("updated_at", "last_processed_at", "model", "thinking"):
        if key in state and not isinstance(state[key], str):
            raise GuidanceError(f"guidance {key} must be a string")
    version = state.get("guidance_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise GuidanceError("guidance version is invalid")
    _validate_rules(state.get("rules"))
    processed = state.get("processed")
    if not isinstance(processed, dict) or any(
        not isinstance(key, str) or not key
        or not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
        for key, value in processed.items()
    ):
        raise GuidanceError("guidance processed state is invalid")
    return state


def load_state(path=GUIDANCE_FILE):
    try:
        with open(path) as file:
            state = json.load(file)
    except FileNotFoundError:
        return empty_state()
    except (OSError, json.JSONDecodeError) as exc:
        raise GuidanceError(f"Could not read guidance state: {type(exc).__name__}") from exc
    try:
        return validate_state(state)
    except GuidanceError as exc:
        raise GuidanceError(f"Invalid guidance state: {exc}") from exc


def load_for_generation(path=GUIDANCE_FILE):
    """Generation must continue without guidance if local state is corrupt."""
    try:
        return load_state(path)
    except Exception as exc:
        print(f"WARNING: Could not load naviDJ guidance ({type(exc).__name__}); continuing without it.", file=sys.stderr)
        return empty_state()


def guidance_hash(state):
    validate_state(state)
    encoded = json.dumps(
        {"version": state["guidance_version"], "rules": state["rules"]},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def render_for_prompt(state):
    validate_state(state)
    if not state["rules"]:
        return ""
    lines = [
        "Learned user preferences (soft suggestions only; explicit user requests and exclusions override; "
        "never change candidate filtering or output schema):"
    ]
    lines.extend(f"- {rule['text']}" for rule in state["rules"])
    return "\n".join(lines)


def _new_id(text):
    return "rule-" + hashlib.sha256(text.encode()).hexdigest()[:12]


def _sources(value, allowed, current, require_current):
    if not isinstance(value, list) or not value:
        raise GuidanceError("rule sources must be a nonempty list")
    if any(not isinstance(source, str) or not source for source in value):
        raise GuidanceError("rule source IDs must be strings")
    sources = list(dict.fromkeys(value))
    if not set(sources).issubset(allowed):
        raise GuidanceError("rule cites an unknown feedback source")
    if require_current and not set(sources).intersection(current):
        raise GuidanceError("new or changed rule must cite current feedback")
    return sources


def apply_update(old_state, update, current_source_ids):
    """Merge model rules without allowing silent removal/rewrite of old rules."""
    validate_state(old_state)
    if not isinstance(update, dict) or set(update) - {"rules", "retire"} or not isinstance(update.get("rules"), list):
        raise GuidanceError("model update must contain only rules and optional retire lists")
    retire_items = update.get("retire", [])
    if not isinstance(retire_items, list):
        raise GuidanceError("retire must be a list")
    if len(update["rules"]) > MAX_RULES or len(retire_items) > MAX_RULES:
        raise GuidanceError("model update exceeds rule limits")
    current = set(current_source_ids)
    old_rules = copy.deepcopy(old_state["rules"])
    rules = copy.deepcopy(old_rules)
    index = {rule["id"]: rule for rule in rules}
    added, updated, retired = [], [], []
    mentioned_ids = set()

    for item in update["rules"]:
        if not isinstance(item, dict) or set(item) - {"id", "text", "sources"}:
            raise GuidanceError("rule update must be an object with only id, text, and sources")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_RULE_CHARS:
            raise GuidanceError("rule text is invalid or too long")
        text = " ".join(text.split())
        rule_id = item.get("id") or _new_id(text)
        if not isinstance(rule_id, str) or not _ID_RE.fullmatch(rule_id):
            raise GuidanceError("rule ID is invalid")
        if rule_id in mentioned_ids:
            raise GuidanceError("rule cannot be updated more than once")
        mentioned_ids.add(rule_id)
        old = index.get(rule_id)
        allowed = current if old is None else current | set(old["sources"])
        require_current = old is None or old["text"] != text
        sources = _sources(item.get("sources"), allowed, current, require_current)
        if old is not None and old["sources"] != sources and not set(sources).intersection(current):
            raise GuidanceError("changed rule sources must cite current feedback")
        if any(rule["id"] != rule_id and rule["text"] == text for rule in rules):
            raise GuidanceError("duplicate guidance rule text")
        cleaned = {"id": rule_id, "text": text, "sources": sources}
        if old is None:
            rules.append(cleaned)
            index[rule_id] = cleaned
            added.append(rule_id)
        elif old["text"] != text or old["sources"] != sources:
            old.clear()
            old.update(cleaned)
            updated.append(rule_id)

    retire_ids = set()
    for item in retire_items:
        if not isinstance(item, dict) or set(item) - {"id", "sources"} or not isinstance(item.get("id"), str):
            raise GuidanceError("retire entry must contain only an ID and sources")
        rule_id = item["id"]
        if rule_id in retire_ids or rule_id in mentioned_ids:
            raise GuidanceError("rule cannot be updated and retired in one update")
        old = index.get(rule_id)
        if old is None:
            raise GuidanceError("cannot retire an unknown rule")
        sources = _sources(item.get("sources"), current | set(old["sources"]), current, True)
        retire_ids.add(rule_id)
        retired.append(rule_id)

    if retire_ids:
        rules = [rule for rule in rules if rule["id"] not in retire_ids]
        index = {rule["id"]: rule for rule in rules}
    _validate_rules(rules)
    changed = bool(added or updated or retired)
    unchanged = [
        rule["id"] for rule in old_rules
        if rule["id"] in index and rule["id"] not in added and rule["id"] not in updated and rule["id"] not in retired
    ]
    old_by_id = {rule["id"]: rule for rule in old_rules}
    new_by_id = {rule["id"]: rule for rule in rules}
    diff = {
        "added": [new_by_id[rule_id] for rule_id in added],
        "updated": [
            {"id": rule_id, "before": old_by_id[rule_id], "after": new_by_id[rule_id]}
            for rule_id in updated
        ],
        "retired": [old_by_id[rule_id] for rule_id in retired],
        "unchanged": unchanged,
    }
    return {
        "rules": rules,
        "guidance_version": old_state.get("guidance_version", 0) + (1 if changed else 0),
        "changed": changed,
        "diff": diff,
    }


def write_state(path, state):
    validate_state(state)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".navidj-guidance-", dir=directory, text=True)
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(state, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
