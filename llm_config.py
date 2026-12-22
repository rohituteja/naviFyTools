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


def load_config(path=None, secrets=None):
    """Load JSON, or convert legacy INI when the JSON file does not exist."""
    path = _path(path)
    try:
        with open(path) as file:
            config = json.load(file)
    except FileNotFoundError:
        if secrets is None:
            secrets = _read_ini()
        return legacy_config(secrets)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid LLM JSON config {path}: {exc.msg}") from None
    if not isinstance(config, dict):
        raise ValueError("LLM JSON config must be an object")
    return config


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
    return config
