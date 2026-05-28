# Contributing

Thanks for your interest in contributing to `pixeltable-haystack`!

## Development Setup

```bash
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest tests/ -v
```

Tests use deterministic fake embeddings and require no API keys.

## Code Style

```bash
ruff check .
ruff format .
```

## Pull Requests

1. Fork the repo and create a branch from `main`.
2. Add tests for any new functionality.
3. Run `ruff check . && ruff format --check .` and fix any issues.
4. Run `pytest tests/ -v` and ensure all tests pass.
5. Open a PR with a clear description.
