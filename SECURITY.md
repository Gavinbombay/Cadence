# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.0.x` | Yes |

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately through GitHub Security Advisories on this repository (`https://github.com/Gavinbombay/Cadence/security/advisories/new`) or privately to the maintainer before opening a public issue.

Include:
- Affected file, endpoint, or backend
- Steps to reproduce with sanitized inputs
- Expected vs observed security boundary behavior

Do not include live credentials, private tokens, or sensitive user payloads in vulnerability reports, issues, or pull requests.

## Detailed Trust Boundaries

For loopback binding guarantees, request size limits (`2 MiB`), offline runtime guarantees, and deployment guidance, see [docs/SECURITY.md](docs/SECURITY.md) and [AUDIT.md](AUDIT.md).
