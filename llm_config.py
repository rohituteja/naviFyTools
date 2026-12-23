"""JSON generation-provider defaults shared by naviDJ and the web app.

The provider shape mirrors OpenClaw's ``models.providers`` entries.  The
naviDJ-specific defaults live under ``naviDJ``; no OpenClaw plugin or secret
store is involved.  If llm_config.json is absent, current INI settings are
converted in memory so an existing installation keeps working until its first
LLM settings save.
"""

import json
import os
import tempfile

import requests

from ollama_utils import normalize_ollama_url


CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_config.json")
GENERATION_KEYS = {"provider", "model", "chunk_size", "thinking_enabled", "picker_max_tokens", "metadata_max_tokens"}
SETTING_KEYS = {"chunk_size", "picker_max_tokens", "metadata_max_tokens"}
SELF_IMPROVEMENT_FORM_KEYS = {
    "self_improvement_provider", "self_improvement_model",
    "self_improvement_thinking", "self_improvement_follow_main",
}


def _path(path=None):
    return path or os.environ.get("NAVIDJ_LLM_CONFIG") or CONFIG_FILE


def _bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _int(value, name):
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer") from None
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _read_ini(path=None):
    import configparser

    parser = configparser.ConfigParser(interpolation=None)
    parser.read(path or os.path.join(os.path.dirname(__file__), "secrets.txt"))
    return parser


def legacy_config(secrets):
    """Convert existing INI generation settings without changing embeddings."""
    llm = secrets["llm"] if secrets.has_section("llm") else {}
    mode = str(llm.get("mode", "provider")).lower()
    provider = str(llm.get("provider", "")).strip() if mode == "provider" else mode
    model = str(llm.get("model", "")).strip()
    providers = {}
    for section in secrets.sections():
        if section not in {"stinkyserver", "ollama"} or not secrets.has_option(section, "base"):
            continue
        if str(secrets.get(section, "role", fallback="")).lower() == "embedding":
            continue
        api = str(secrets.get(section, "api", fallback="")).strip()
        if not api:
            api = "ollama" if mode == "ollama" and section == "ollama" else "openai-completions"
        providers[section] = {
            "baseUrl": secrets.get(section, "base"),
            "api": api,
            "apiKey": secrets.get(section, "api_key", fallback="local") or "local",
            "models": [],
        }
        if section == provider and model and model not in [m.get("id") for m in providers[section]["models"]]:
            providers[section]["models"].append({"id": model})
    ref = f"{provider}/{model}" if provider and model else ""
    defaults = {
        "chunk_size": _int(llm.get("chunk_size", 200), "chunk_size"),
        "picker_max_tokens": _int(llm.get("picker_max_tokens", 800), "picker_max_tokens"),
        "metadata_max_tokens": _int(llm.get("metadata_max_tokens", 600), "metadata_max_tokens"),
        "thinking_enabled": _bool(llm.get("thinking_enabled", "off")),
    }
    return {
        "models": {"providers": providers},
        "agents": {"defaults": {"model": {"primary": ref}}},
        "naviDJ": defaults,
    }


def load_json_config(path=None):
    """Load generation JSON without reading INI secrets or embeddings."""
    path = _path(path)
    try:
        with open(path) as file:
            config = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid LLM JSON config {path}: {exc.msg}") from None
    if not isinstance(config, dict):
        raise ValueError("LLM JSON config must be an object")
    return config


def load_config(path=None, secrets=None):
    """Load JSON, or convert legacy INI when the JSON file does not exist."""
    try:
        return load_json_config(path)
    except FileNotFoundError:
        if secrets is None:
            secrets = _read_ini()
        return legacy_config(secrets)


def write_config(config, path=None):
    """Atomically save JSON with owner-only permissions."""
    path = _path(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".llm-config-", dir=directory, text=True)
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(config, file, indent=2)
            file.write("\n")
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def provider_map(config):
    providers = config.get("models", {}).get("providers", {})
    if not isinstance(providers, dict):
        raise ValueError("models.providers must be an object")
    return {
        provider_id: provider for provider_id, provider in providers.items()
        if str(provider.get("role", "chat")).lower() != "embedding"
    }


def normalize_api(api):
    value = str(api or "").strip().lower()
    if value in {"ollama", "ollama-native"}:
        return "ollama"
    if value in {"openai", "openai-completions", "openai-compatible", "chat-completions"}:
        return "openai-completions"
    raise ValueError(f"Unsupported provider API '{api}'; use ollama or openai-completions")


def selection(config):
    """Return saved (provider, model), including OpenClaw primary references."""
    ref = config.get("agents", {}).get("defaults", {}).get("model", {}).get("primary", "")
    if isinstance(ref, dict):
        ref = ref.get("primary", "")
    if not ref:
        defaults = config.get("naviDJ", {})
        if defaults.get("provider"):
            ref = str(defaults.get("model", ""))
            prefix = f"{defaults['provider']}/"
            if ref and not ref.startswith(prefix):
                ref = prefix + ref
        else:
            ref = defaults.get("model", "")
    if not ref:
        legacy = config.get("llm", {})
        ref = legacy.get("model", "")
        if legacy.get("provider") and ref and not ref.startswith(f"{legacy['provider']}/"):
            ref = f"{legacy['provider']}/{ref}"
    ref = str(ref or "")
    provider, separator, model = ref.partition("/")
    if not separator:
        provider, model = ref, ""
    return provider.strip(), model.strip()


def setting(config, key, default=None):
    values = config.get("naviDJ", {})
    if key in values:
        return values[key]
    return config.get("llm", {}).get(key, default)


def thinking_enabled(config):
    provider, model = selection(config)
    value = setting(config, "thinking_enabled", None)
    if value is None:
        params = config.get("agents", {}).get("defaults", {}).get("models", {}).get(
            f"{provider}/{model}", {}
        ).get("params", {})
        value = params.get("thinking", "off")
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"", "0", "false", "off", "none"}


def public_defaults(config):
    provider, model = selection(config)
    return {
        "provider": provider,
        "model": model,
        "chunk_size": _int(setting(config, "chunk_size", 200), "chunk_size"),
        "thinking_enabled": thinking_enabled(config),
        "picker_max_tokens": _int(setting(config, "picker_max_tokens", 800), "picker_max_tokens"),
        "metadata_max_tokens": _int(setting(config, "metadata_max_tokens", 600), "metadata_max_tokens"),
    }


def api_key(provider):
    value = provider.get("apiKey", provider.get("api_key", ""))
    if isinstance(value, dict):
        # OpenClaw secret references are not naviDJ credentials. Fail clearly
        # instead of sending a secret-store identifier as a password.
        raise ValueError("provider apiKey must be a literal string, not a secret-store reference")
    return str(value or "")


def _model_ids(payload):
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("models", []))
    if not isinstance(payload, list):
        return []
    result = []
    for item in payload:
        if isinstance(item, str):
            model = item
        elif isinstance(item, dict):
            model = item.get("id") or item.get("name") or item.get("model")
        else:
            model = None
        if model and model not in result:
            result.append(str(model))
    return result


def model_metadata(config, provider_id, model_id):
    """Return saved model metadata, or an empty object when not advertised."""
    provider = provider_map(config).get(provider_id)
    if not provider:
        raise ValueError(f"Unknown generation provider '{provider_id}'")
    for item in provider.get("models", []) or []:
        if not isinstance(item, dict):
            continue
        item_id = item.get("id") or item.get("name") or item.get("model")
        if str(item_id or "") == model_id:
            return item
    return {}


def self_improvement_selection(config):
    """Resolve independent self-improvement model without changing DJ defaults."""
    defaults = config.get("naviDJ", {})
    if not isinstance(defaults, dict):
        raise ValueError("naviDJ config must be an object")
    values = defaults.get("selfImprovement", {})
    if not isinstance(values, dict):
        raise ValueError("naviDJ.selfImprovement must be an object")
    main_provider, main_model = selection(config)
    ref = values.get("model")
    if isinstance(ref, dict):
        if set(ref) != {"primary"} or not isinstance(ref.get("primary"), str):
            raise ValueError("naviDJ.selfImprovement.model must be provider/model")
        ref = ref["primary"]
    if ref is not None and not isinstance(ref, str):
        raise ValueError("naviDJ.selfImprovement.model must be provider/model")
    explicit = bool(ref and ref.strip())
    if explicit:
        provider, separator, model = ref.partition("/")
        if not separator:
            raise ValueError("naviDJ.selfImprovement.model must be provider/model")
    else:
        provider, model = main_provider, main_model
    provider, model = provider.strip(), model.strip()
    if not provider or not model:
        raise ValueError("Self-improvement provider/model is required")
    providers = provider_map(config)
    if provider not in providers:
        raise ValueError(f"Unknown self-improvement provider '{provider}'")
    if explicit and model not in _model_ids(providers[provider].get("models", [])):
        raise ValueError(f"Self-improvement model '{provider}/{model}' is not saved in models.providers")
    return provider, model, values, explicit


def resolve_self_thinking(config, provider_id, model_id, requested="on"):
    """Resolve feature thinking request against saved model capabilities.

    Boolean mode is used when no level metadata exists. Explicit levels require
    a valid capability/map and never silently degrade to a different setting.
    """
    if isinstance(requested, bool):
        requested = "on" if requested else "off"
    value = str(requested or "on").strip().lower()
    aliases = {"true": "on", "yes": "on", "enabled": "on", "false": "off", "no": "off", "disabled": "off"}
    value = aliases.get(value, value)
    metadata = model_metadata(config, provider_id, model_id)
    compat = metadata.get("compat", {}) if isinstance(metadata, dict) else {}
    if not isinstance(compat, dict):
        compat = {}
    supported = compat.get("supportedReasoningEfforts", [])
    supported = [str(item).strip().lower() for item in supported if isinstance(item, (str, int, float)) and not isinstance(item, bool)] if isinstance(supported, list) else []
    effort_map = compat.get("reasoningEffortMap", {})
    if not isinstance(effort_map, dict):
        effort_map = {}
    effort_map = {
        str(key).strip().lower(): str(val).strip().lower()
        for key, val in effort_map.items()
        if isinstance(val, (str, int, float)) and not isinstance(val, bool)
    }
    result = {
        "requested": value,
        "enabled": value not in {"off", "none", "false", "0"},
        "mode": "boolean",
        "level": None,
        "model": metadata,
    }
    off_values = {"off", "none", "false", "0"}

    if value in off_values:
        mapped = effort_map.get("off", effort_map.get("none"))
        if mapped and mapped not in {"off", "none"}:
            raise ValueError(f"Model {provider_id}/{model_id} cannot disable thinking at this level")
        if mapped and supported and mapped not in supported:
            raise ValueError(f"Model {provider_id}/{model_id} does not advertise thinking-off support")
        return result

    if value in {"on", "default"}:
        mapped = effort_map.get("max")
        if mapped is None and "max" in supported:
            mapped = "max"
        if mapped and mapped not in off_values and (not supported or mapped in supported):
            result.update({"mode": "level", "level": mapped, "enabled": True})
            provider = provider_map(config)[provider_id]
            if normalize_api(provider.get("api", "openai-completions")) == "ollama":
                result.update({"mode": "boolean", "level": None})
        return result

    if value not in effort_map and value not in supported:
        raise ValueError(f"Thinking level '{value}' is not supported by model {provider_id}/{model_id} metadata")
    mapped = effort_map.get(value, value)
    if supported and mapped not in supported:
        raise ValueError(f"Thinking level '{value}' maps to unsupported value '{mapped}' for {provider_id}/{model_id}")
    if mapped in off_values:
        result.update({"enabled": False, "mode": "boolean", "level": None})
    else:
        result.update({"enabled": True, "mode": "level", "level": mapped})
    return result


def public_self_improvement_defaults(config):
    """Return browser-safe self-improvement settings without changing DJ defaults."""
    defaults = config.get("naviDJ", {})
    values = defaults.get("selfImprovement", {}) if isinstance(defaults, dict) else {}
    if not isinstance(values, dict):
        values = {}
    main_provider, main_model = selection(config)
    raw_ref = values.get("model")
    follow_main = not bool(raw_ref)
    try:
        provider, model, values, explicit = self_improvement_selection(config)
        thinking = resolve_self_thinking(config, provider, model, values.get("thinking", "on"))
        return {
            "provider": provider,
            "model": model,
            "follow_main": not explicit,
            "thinking": thinking["requested"],
            "thinking_mode": thinking["mode"],
            "thinking_enabled": thinking["enabled"],
            "thinking_level": thinking["level"],
        }
    except ValueError as exc:
        # Keep settings page usable so invalid saved values can be corrected.
        raw_provider, raw_model = main_provider, main_model
        if isinstance(raw_ref, str) and "/" in raw_ref:
            raw_provider, raw_model = raw_ref.split("/", 1)
        return {
            "provider": raw_provider or main_provider,
            "model": raw_model or ("" if follow_main else main_model),
            "follow_main": follow_main,
            "thinking": str(values.get("thinking", "on")),
            "error": str(exc),
        }


def discover_models(provider):
    """Discover IDs from Ollama native or OpenAI-compatible provider APIs."""
    api = normalize_api(provider.get("api", "openai-completions"))
    base = str(provider.get("baseUrl", provider.get("base_url", provider.get("base", "")))).rstrip("/")
    if not base:
        raise ValueError("provider baseUrl is required")
    headers = {}
    key = api_key(provider)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if api == "ollama":
        native_url = normalize_ollama_url(base) + "/tags"
        try:
            response = requests.get(native_url, headers=headers, timeout=5)
            response.raise_for_status()
            return _model_ids(response.json())
        except Exception as native_error:
            # Open WebUI exposes the compatible /models endpoint even when the
            # provider is labeled ollama. This is API fallback, not a provider
            # fallback: the configured provider ID and credentials stay fixed.
            compatible_url = base + "/models"
            try:
                response = requests.get(compatible_url, headers=headers, timeout=5)
                response.raise_for_status()
                return _model_ids(response.json())
            except Exception:
                raise RuntimeError(f"Ollama model discovery failed: {native_error}") from None
    response = requests.get(base + "/models", headers=headers, timeout=5)
    response.raise_for_status()
    return _model_ids(response.json())


def public_provider(provider_id, provider):
    """Browser-safe provider metadata; never return apiKey/api_key values."""
    try:
        key_set = bool(api_key(provider))
    except ValueError:
        key_set = True
    return {
        "id": provider_id,
        "label": provider.get("label", provider_id),
        "base": provider.get("baseUrl", provider.get("base_url", provider.get("base", ""))),
        "api": normalize_api(provider.get("api", "openai-completions")),
        "api_key_set": key_set,
        "models": _model_ids(provider.get("models", [])),
    }


def _update_self_improvement_form(config, llm, providers):
    if not any(key in llm for key in SELF_IMPROVEMENT_FORM_KEYS):
        return
    defaults = config.setdefault("naviDJ", {})
    values = defaults.setdefault("selfImprovement", {})
    if not isinstance(values, dict):
        raise ValueError("naviDJ.selfImprovement must be an object")

    follow_submitted = "self_improvement_follow_main" in llm
    follow = _bool(llm.get("self_improvement_follow_main", False)) if follow_submitted else False
    provider_submitted = "self_improvement_provider" in llm
    model_submitted = "self_improvement_model" in llm
    current_ref = values.get("model")
    if isinstance(current_ref, dict):
        current_ref = current_ref.get("primary", "")
    if isinstance(current_ref, str) and "/" in current_ref:
        current_provider, current_model = current_ref.split("/", 1)
    else:
        current_provider, current_model = selection(config)

    if follow:
        values["model"] = None
    elif model_submitted and not provider_submitted and not str(llm.get("self_improvement_model") or "").strip():
        values["model"] = None
    elif provider_submitted or model_submitted:
        provider_id = str(llm.get("self_improvement_provider", current_provider)).strip()
        if provider_id not in providers:
            raise ValueError(f"Unknown self-improvement provider '{provider_id}'")
        if provider_submitted and not model_submitted and provider_id != current_provider:
            raise ValueError("Select a self-improvement model for the new provider")
        raw_model = current_model if not model_submitted else llm.get("self_improvement_model")
        model = str(raw_model or "").strip()
        if not model:
            raise ValueError("Select a self-improvement model; discovery may be offline")
        models = providers[provider_id].setdefault("models", [])
        if model not in _model_ids(models):
            models.append({"id": model})
        values["model"] = f"{provider_id}/{model}"
    elif follow_submitted and not follow and not values.get("model"):
        raise ValueError("Select a self-improvement model or follow main DJ")

    if "self_improvement_thinking" in llm or provider_submitted or model_submitted or follow:
        provider_id, model_id, _, _ = self_improvement_selection(config)
        requested = llm.get("self_improvement_thinking", values.get("thinking", "on"))
        thinking = resolve_self_thinking(config, provider_id, model_id, requested)
        values["thinking"] = thinking["requested"]


def update_from_form(config, form):
    """Apply the existing flat form payload to saved JSON defaults."""
    providers = provider_map(config)
    current_provider, current_model = selection(config)
    llm = form.get("llm") or {}
    for provider_id, fields in form.items():
        if provider_id == "llm" or provider_id not in providers or not isinstance(fields, dict):
            continue
        provider = providers[provider_id]
        base = fields.get("base", fields.get("baseUrl"))
        if base is not None:
            base = str(base).strip()
            if not base:
                raise ValueError(f"{provider_id}.base cannot be empty")
            provider["baseUrl"] = base
        api = fields.get("api")
        if api is not None:
            provider["api"] = normalize_api(api)
        key = fields.get("api_key", fields.get("apiKey"))
        if key is not None and str(key) != "":
            provider["apiKey"] = str(key)
    if "provider" in llm or "model" in llm:
        provider_id = str(llm.get("provider", current_provider)).strip()
        if provider_id == "provider":
            provider_id = current_provider
        model = llm.get("model")
        if provider_id == current_provider and (model is None or not str(model).strip()):
            model = current_model
        model = str(model or "").strip()
        if not provider_id or provider_id not in providers:
            raise ValueError(f"Unknown generation provider '{provider_id}'")
        if not model:
            raise ValueError(f"Select a saved model for {provider_id}; discovery may be offline")
        models = providers[provider_id].setdefault("models", [])
        if model not in _model_ids(models):
            models.append({"id": model})
        config.setdefault("agents", {}).setdefault("defaults", {}).setdefault("model", {})["primary"] = f"{provider_id}/{model}"
    for key in SETTING_KEYS | {"thinking_enabled"}:
        if key not in llm:
            continue
        value = llm[key]
        if key == "thinking_enabled":
            config.setdefault("naviDJ", {})[key] = _bool(value)
        else:
            config.setdefault("naviDJ", {})[key] = _int(value, key)
    _update_self_improvement_form(config, llm, providers)
    return config
