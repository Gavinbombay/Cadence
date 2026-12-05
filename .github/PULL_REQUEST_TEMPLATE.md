## Summary

<!-- Briefly describe what this PR changes and why. -->

## Checklist

- [ ] PR title follows Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`).
- [ ] Local Python compilation and offline smoke checks pass (`python3 -B -m py_compile cadence_rerank_server.py examples/lemonade_memory_demo.py` and CI smoke suite).
- [ ] Linter check (`uvx ruff check` / style check) reviewed for modified Python files.
- [ ] Hygiene check (`crew-scan.py`) passes with `0` hits; no secrets, tokens, or private LAN IPs introduced.
- [ ] Loopback-only default (`127.0.0.1:18648`) and `2 MiB` request cap remain intact.
- [ ] Documentation (`README.md`, `CHANGELOG.md`, `docs/SECURITY.md`) updated if user-facing behavior changed.
