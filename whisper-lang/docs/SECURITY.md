# Whisper Language Security Model & Sandbox Documentation

## Overview

Whisper is designed with security-first principles. This document describes the security model, sandboxing mechanisms, and best practices for secure Whisper applications.

## Security Principles

1. **Least Privilege**: Whisper programs run with minimal permissions by default
2. **Sandbox Isolation**: Untrusted code runs in isolated sandboxes
3. **Explicit Permissions**: Dangerous operations require explicit permission grants
4. **Audit Trail**: All security-sensitive operations are logged

## Sandbox Model

### Default Sandbox

Whisper programs run in a default sandbox with:
- No network access (unless explicitly granted)
- Filesystem access limited to the project directory
- No subprocess execution (unless explicitly granted)
- Memory limits enforced

### Permission System

Permissions are granted via CLI flags or configuration:

```bash
# Allow network access to specific hosts
whisper run --allow-net=127.0.0.1:11435 app.wh

# Allow filesystem write access
whisper run --allow-fs-write=/tmp app.wh

# Allow subprocess execution
whisper run --allow-exec app.wh
```

### Permission Prompt

When a sandboxed script requests new access, Whisper prompts the user:

```
⚠️  Permission Request
Script: app.wh
Requested: network access to 192.168.1.100:8080

Allow? [y/n/always/never]
```

## Network Security

### Network Sandbox

Network access is restricted by default. Programs must explicitly request network permissions:

- `--allow-net` : Allow all network access
- `--allow-net=host:port` : Allow specific host:port combinations
- `--deny-net` : Block all network access (default)

### TLS/SSL

Whisper's HTTP client validates TLS certificates by default. Self-signed certificates are rejected unless `--allow-insecure-tls` is specified.

## Filesystem Security

### Path Traversal Protection

Whisper prevents directory traversal attacks:
- `..` sequences are blocked in file paths
- Symlinks pointing outside allowed directories are rejected
- Absolute paths outside the project root require explicit permission

### File Permissions

Files created by Whisper programs inherit the user's permissions. Sensitive files should be created with restricted permissions (0600).

## Subprocess Security

Subprocess execution requires explicit permission. When allowed:
- Commands are executed without shell interpretation
- Environment variables are filtered
- Working directory is restricted to the project root

## Resource Limits

Whisper enforces resource limits to prevent DoS attacks:

| Resource | Default Limit |
|----------|---------------|
| Memory | 512 MB |
| CPU Time | 30 seconds |
| File Size | 100 MB |
| Network Bandwidth | 10 MB/s |

Limits can be adjusted via CLI flags:
```bash
whisper run --memory-limit=1GB --cpu-limit=60s app.wh
```

## Best Practices

### For Developers

1. **Request minimal permissions**: Only request the permissions your program needs
2. **Validate inputs**: Never trust user input or external data
3. **Use secure defaults**: Prefer HTTPS over HTTP, validate certificates
4. **Handle errors securely**: Don't leak sensitive information in error messages

### For Users

1. **Review permission requests**: Understand what access you're granting
2. **Use `--allow-net` sparingly**: Prefer specific host:port restrictions
3. **Monitor resource usage**: Watch for programs consuming excessive resources
4. **Keep Whisper updated**: Security fixes are released regularly

## Security Auditing

### Audit Log

Whisper maintains an audit log of security-sensitive operations:

```
[2026-12-13 01:00:00] PERMISSION_GRANTED network 127.0.0.1:11435 by user
[2026-12-13 01:00:05] FILE_WRITE /tmp/output.txt (1024 bytes)
[2026-12-13 01:00:10] EXECUTION_DENIED subprocess "rm -rf /"
```

Audit logs are written to `~/.whisper/audit.log` by default.

### Security Scanning

Run security scans on Whisper programs:

```bash
whisper lint --security app.wh
whisper audit app.wh
```

## Reporting Vulnerabilities

To report a security vulnerability:

1. Email: security@whisper-lang.org
2. Include: Description, reproduction steps, impact assessment
3. Response time: 48 hours for acknowledgement, 7 days for fix

**Do not** publicly disclose vulnerabilities before a fix is available.

## Compliance

Whisper aims to comply with:
- OWASP Top 10 security risks
- CWE (Common Weakness Enumeration) guidelines
- Principle of least privilege

## Future Enhancements

Planned security features:
- Capability-based security model
- Cryptographic signing of Whisper programs
- Runtime intrusion detection
- Secure enclave support for sensitive operations
