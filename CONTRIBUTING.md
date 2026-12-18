# Contributing

Thanks for your interest in `gnn-audit`!

## Development setup

```bash
git clone https://github.com/ftmsadeghi/gnn-audit.git
cd gnn-audit
pip install -e .
python -m pytest tests/
```

## Adding a check

Each check lives in `src/gnn_audit/core.py` and returns findings with a level
(`error`, `warning`, or `info`), a count, a concrete example, and a fix
suggestion. Please add a unit test in `tests/test_gnn_audit.py` for any new
check, including a case that should *not* trigger it.

## Reporting bugs

Please include the smallest graph (dict form is fine) that reproduces the
problem and the report output you got.
