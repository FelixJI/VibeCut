"""Choose an exact local inference target without loading or contacting a model."""

from __future__ import annotations

from dataclasses import dataclass

from vibecut.analysis.errors import AIUnavailableError, NoVisionError


@dataclass(frozen=True)
class _Model:
    id: str
    key: str
    variant: str | None
    quantization: str | None
    state: str | None
    vision: bool | None


def _invalid() -> AIUnavailableError:
    return AIUnavailableError("本地服务的模型清单不完整或存在冲突，请检查服务", code="invalid-model-list")


def _name(value) -> str:
    if not isinstance(value, str) or not value or not value.isprintable() or value.strip() != value:
        raise _invalid()
    return value


def _vision(row: dict, api: str) -> bool | None:
    caps = row.get("capabilities", {})
    if api == "/api/v0/models" and isinstance(caps, list):
        # Legacy tags such as "tool_use" are not a vision declaration.
        # Validate their shape, then use the explicit flag or the model type.
        for tag in caps:
            _name(tag)
        caps = {}
    if not isinstance(caps, dict):
        raise _invalid()
    flags = [item["vision"] for item in (caps, row) if "vision" in item]
    if any(type(flag) is not bool for flag in flags) or len(set(flags)) > 1:
        raise _invalid()
    kind = _name(row["type"]) if "type" in row else None
    if kind in ("embeddings", "embedding", "decision"):
        return False
    if api == "/api/v1/models" and kind != "llm":
        raise _invalid()
    if api == "/api/v0/models" and kind is not None:
        # Legacy LM Studio distinguishes "llm" and "vlm". Its newer
        # endpoint uses "llm" for both and reports capabilities instead.
        if kind != "vlm" and flags and flags[0]:
            raise _invalid()
        if not flags:
            return kind == "vlm"
    if flags:
        return flags[0]
    return None


def model_options(api: str, data) -> dict[str, _Model]:
    if api not in ("/api/v1/models", "/api/v0/models", "/v1/models"):
        raise _invalid()
    native = api == "/api/v1/models"
    rows = data.get("models" if native else "data") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise _invalid()
    models = {}
    keys = set()
    for row in rows:
        if not isinstance(row, dict):
            raise _invalid()
        key = _name(row.get("key" if native else "id"))
        if key in keys:
            raise _invalid()
        keys.add(key)
        vision = _vision(row, api)
        quantization = row.get("quantization")
        if isinstance(quantization, dict):
            quantization = _name(quantization.get("name"))
        elif quantization is not None:
            quantization = _name(quantization)
        variant = None
        if "variants" in row or "selected_variant" in row:
            variants = row.get("variants")
            variant = _name(row.get("selected_variant"))
            if (not isinstance(variants, list) or variant not in variants
                    or len({_name(v) for v in variants}) != len(variants)):
                raise _invalid()
        if native:
            # A model on disk can have zero, one or several named instances.
            # The chat request must address an instance, never guess an alias.
            instances = row.get("loaded_instances")
            if not isinstance(instances, list) or not all(isinstance(i, dict) for i in instances):
                raise _invalid()
            names = [_name(i.get("id")) for i in instances] or [key]
            state = "loaded" if instances else "not-loaded"
            if row.get("state", state) != state or any(i.get("state", state) != state for i in instances):
                raise _invalid()
        else:
            names = [key]
            state = row.get("state")
            if "state" in row:
                state = _name(state)
        for name in names:
            if name in models:
                raise _invalid()
            models[name] = _Model(name, key, variant, quantization, state, vision)
    # An alias that is also another listing's disk key cannot be
    # disambiguated by passing that same name to chat.
    if any(m.id in keys and m.id != m.key for m in models.values()):
        raise _invalid()
    return models


def choose_model(api: str, data, requested: str | None, *, allow_jit_load: bool = False) -> dict:
    """Only auto-select one confirmed, already loaded vision instance.

    A compatible server may expose nothing but IDs. Keep that path available
    by explicit choice, recording that load state and vision remain unknown.
    """
    return select_model(model_options(api, data), requested, allow_jit_load=allow_jit_load)


def select_model(options, requested, *, allow_jit_load=False):
    if not options:
        raise AIUnavailableError("本地服务没有列出模型，请先加载视觉模型", code="model-not-found")
    available = sorted(options)
    if requested is None:
        ready = [m for m in options.values() if m.state == "loaded" and m.vision is True]
        if len(ready) != 1:
            raise AIUnavailableError(
                f"无法确认唯一已加载的视觉模型，请先加载或通过 --model 明确指定，服务列出 {available!r}",
                code="model-choice-required",
            )
        model = ready[0]
    elif requested not in options:
        raise AIUnavailableError(
            f"未找到 --model {requested!r}，请核对实例名称，服务列出 {available!r}", code="model-not-found",
        )
    else:
        model = options[requested]
    if model.vision is False:
        raise NoVisionError(f"模型 {model.id!r} 不支持图像，请用 --model 指定视觉模型")
    info = {"requested_id": requested, "available": available, "id": model.id,
            "key": model.key, "variant": model.variant, "quantization": model.quantization,
            "state": model.state, "vision": model.vision}
    if model.state not in (None, "loaded"):
        if model.state != "not-loaded" or not allow_jit_load:
            raise AIUnavailableError(f"请先加载视觉模型 {model.id!r}，当前状态 {model.state!r}",
                                     code="model-not-loaded")
        info["jit_load"] = True
    return info
