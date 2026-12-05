# Contributing to Cadence

Thank you for contributing to Cadence. Keep changes focused, reproducible, and free of secrets or machine-specific hostnames.

## Branching & Commit Style

- Open a short-lived branch off `main` (for example, `feat/xdna2-bench`, `fix/tokenizer-padding`, or `docs/quickstart-update`).
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages and PR titles:
  - `feat(<scope>): ...`
  - `fix(<scope>): ...`
  - `docs(<scope>): ...`
  - `test(<scope>): ...`
  - `refactor(<scope>): ...`
  - `chore(<scope>): ...`

## Local Verification

Before opening a pull request, run the same offline checks executed in `.github/workflows/ci.yml`:

```sh
# 1. Bytecode compile check
python3 -B -m py_compile cadence_rerank_server.py examples/lemonade_memory_demo.py

# 2. Optional lint check with ruff (via uvx)
uvx ruff check cadence_rerank_server.py examples/lemonade_memory_demo.py

# 3. CLI help and JSON artifact check
python3 -B cadence_rerank_server.py --help > /dev/null
python3 -B -c "import json; json.load(open('artifacts/a15_lemonade_live_demo.json', encoding='utf-8'))"

# 4. Run offline tokenizer and loopback HTTP smoke tests (matches CI)
pytest -q || python3 -B -c "import cadence_rerank_server as srv; assert srv.MAX_REQUEST_BYTES == 2 * 1024 * 1024; print('OK')"
```

## Hygiene & Security

- Run the repository hygiene scanner (`crew-scan.py`) when available and ensure `0` hits before pushing.
- Never commit API keys, bearer tokens, private LAN IPs, or personal paths.
- Keep `cadence_rerank_server.py` loopback-only by default (`127.0.0.1:18648`) and preserve the `2 MiB` POST body limit.
- Avoid em dashes and en dashes in docs, comments, and commit messages.

## Benchmark Receipts

If you profile Cadence on new NPU, iGPU, or CPU hardware, please submit a reproducible receipt using the **Benchmark Receipt** issue template with exact hardware, runtime versions, p50 latency, Spearman rank correlation vs FP32, and discrete VRAM delta.
