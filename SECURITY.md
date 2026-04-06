# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.1.x   | ✅ Active  |
| 1.0.x   | ⚠️ Critical fixes only |
| < 1.0   | ❌ Unsupported |

## Reporting a Vulnerability

**Do NOT open a public GitHub issue for security vulnerabilities.**

Instead, please report security issues via one of these channels:

1. **GitHub Private Vulnerability Reporting** (preferred):
   Navigate to the [Security Advisories](https://github.com/siddharth-bhalsod/rag-production-patterns/security/advisories/new) page and submit a private report.

2. **Email**: Send a detailed report to the maintainer (see CONTRIBUTORS.md for contact).

### What to Include

- Description of the vulnerability
- Steps to reproduce
- Impact assessment (what data/systems could be affected)
- Suggested fix (if you have one)

### Response Timeline

- **Acknowledgement**: Within 48 hours
- **Assessment**: Within 7 days
- **Fix release**: Within 30 days for critical issues

### Scope

The following are in scope for this project:

| Area | In Scope |
|------|----------|
| API key leakage through logs or errors | ✅ |
| Injection attacks via document content | ✅ |
| Denial of service through resource exhaustion | ✅ |
| Dependency vulnerabilities (CVEs) | ✅ |
| Prompt injection in RAG pipeline output | ✅ |
| Path traversal in document loader | ✅ |

### Out of Scope

- Vulnerabilities in upstream dependencies (report to the respective project)
- Issues requiring physical access to the machine
- Social engineering attacks

## Security Best Practices for Users

### API Key Management

```bash
# ✅ DO: Use environment variables
export OPENAI_API_KEY="sk-..."

# ✅ DO: Use .env files (gitignored)
cp .env.example .env

# ❌ DON'T: Hardcode keys in source code
# ❌ DON'T: Commit .env files to version control
# ❌ DON'T: Log API keys or include them in error messages
```

### Input Validation

This library enforces guardrails on input sizes:
- **Maximum file size**: 50 MB per file
- **Maximum ingest batch**: 10,000 documents per call
- **Maximum text length** (semantic chunker): 10 MB per document

These limits prevent accidental or malicious resource exhaustion.

### Dependency Security

We recommend running security audits regularly:

```bash
# Check for known vulnerabilities
pip install safety
safety check

# Static security analysis
pip install bandit
bandit -r src/
```

## Security-Related Configuration

| Setting | Default | Purpose |
|---------|---------|---------|
| `_MAX_FILE_SIZE_BYTES` | 50 MB | Prevents memory exhaustion from large files |
| `_MAX_INGEST_BATCH` | 10,000 | Prevents API abuse from batch ingestion |
| `_MAX_TEXT_LENGTH` | 10 MB | Prevents semantic chunker from processing oversized text |
