# Contributing to FrameCore

Thank you for your interest in contributing to FrameCore!

## Development Setup

```bash
git clone https://github.com/waybe123/FrameCore.git
cd FrameCore
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -e ".[dev,torch]"
```

## Running Tests & Linting

```bash
ruff check src tests
pytest --cov=framecore --cov-report=term-missing
```

## Guidelines

- Keep all public APIs typed (`py.typed` / PEP 561) and documented with concise docstrings.
- Never load full video files into memory inside streaming readers or datasets.
- Add unit or synthetic ground-truth tests for any new CV analyzer or pipeline operator.
- Never commit large binary datasets or unverified benchmark numbers.
