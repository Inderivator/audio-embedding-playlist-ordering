# Contributing

This file describes the conventions to follow when working on this repository. It is
intended as **local context** for AI coding agents (and humans) contributing to the
project, and it is deliberately **not committed** (see `.gitignore`).

## Language

- **Commits**: write commit messages in **English**.
- **Code**: variable names, function names, docstrings, and inline comments in
  **English**.
- **Documentation**: READMEs, design notes, and any multi-line docs in **English**.
- **Chat replies**: AI assistants must reply to the user in **French**, even though
  commits, code, and documentation remain in **English**.

## Engineering standards

The structure and the code should meet the bar of an **AI research engineer**:

- **Reproducibility first**: every experiment must be reproducible from a clean
  checkout. Pin seeds, versions, and configuration explicitly. Never rely on hidden
  state or notebook-only state.
- **Modularity**: keep logic in small, single-purpose functions with clear
  contracts. Notebooks should orchestrate, not implement.
- **Typing**: use type hints on public functions and dataclasses where it clarifies
  the API. Keep data schemas explicit (e.g., manifest columns, track ids).
- **Documentation**: every public function has a docstring describing inputs,
  outputs, and side effects. Non-trivial design decisions are documented next to
  the code, not only in chat.
- **Testing & validation**: prefer small, fast, deterministic tests. When adding a
  metric or model, include a sanity check (e.g., identity/permutation baselines).
- **Numerical care**: be explicit about preprocessing (centering, whitening,
  normalization), similarity definitions, and metrics. Document why each choice is
  made.
- **Performance & caching**: cache expensive artifacts (embeddings, converted
  audio) under a clear, tagged directory structure. Never silently recompute.
- **Error handling**: fail loudly and early on invalid inputs; avoid broad
  `except` clauses that hide bugs.
- **Readability**: favor clarity over cleverness. Prefer explicit code over magic
  constants; if a constant is unavoidable, name it.

## Scope discipline

- Do not modify read-only files until they have been explicitly added to the
  conversation / review context.
- Keep changes minimal and focused on the requested task.
- If a request is ambiguous, ask before implementing.
