# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.0.x` | Yes |

## Trust Boundaries

- **Loopback by default**: `cadence_rerank_server.py` binds strictly to `127.0.0.1:18648` by default. Do not bind `--host 0.0.0.0` on untrusted networks without placing an authenticated TLS reverse proxy in front of the server.
- **Request size cap**: Incoming POST bodies on `/v1/rerank` are bounded to `2 MiB` (`MAX_REQUEST_BYTES`) and validated before tokenization.
- **No telemetry or external network calls at runtime**: Once model weights are staged locally, both `cadence_rerank_server.py` and `examples/lemonade_memory_demo.py` communicate exclusively over loopback (`127.0.0.1`).
- **No hardcoded credentials**: The demo client passes the placeholder string `"lemonade"` to the local OpenAI-compatible AMD Lemonade Server endpoint (`http://127.0.0.1:13305/api/v1`).

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories on the repository rather than opening a public issue.
