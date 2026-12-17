"""Audio embedding models for playlist similarity analysis."""

from importlib import import_module

__version__ = "0.1.0"

# Attributes re-exported from submodules. Resolved lazily (PEP 562) so that
# `import playlist_similarity` does not pull in the model backends (torch,
# transformers, torchaudio, ...). Each attribute is imported the first time
# it is accessed, which keeps unrelated submodules usable even if one of
# them has a broken/missing optional dependency.
_LAZY_ATTRS = {
    "ensure_wavs": ("playlist_similarity.data_prep", "ensure_wavs"),
    "available_models": ("playlist_similarity.model_zoo", "available_models"),
    "get_embeddings": ("playlist_similarity.model_zoo", "get_embeddings"),
    "get_embeddings_with_chunks": (
        "playlist_similarity.model_zoo", "get_embeddings_with_chunks",
    ),
    "get_embeddings_all_layers": (
        "playlist_similarity.model_zoo", "get_embeddings_all_layers",
    ),
}

__all__ = ["__version__", *_LAZY_ATTRS]


def __getattr__(name: str):
    """Resolve a re-exported attribute on first access.

    Errors inside the target submodule surface at that point with the
    original traceback, instead of aborting the whole package import.
    """
    try:
        mod_name, attr_name = _LAZY_ATTRS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc
    value = getattr(import_module(mod_name), attr_name)
    # Cache so subsequent lookups skip __getattr__.
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_ATTRS))
