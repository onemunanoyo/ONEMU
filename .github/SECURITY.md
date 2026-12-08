# Security Policy

## Reporting a Vulnerability

Please report security issues **privately** using GitHub's private vulnerability reporting on the **Security** tab ([Report a vulnerability](https://github.com/onemunanoyo/ONEMU/security/advisories/new)).

Include:
- A clear description of the issue and potential impact.
- Minimal reproduction steps, commit hash, OS, and relevant CLI flags / environment variables.
- Whether the finding was reproduced locally or identified via static analysis.

For non-sensitive hardening ideas or bugs safe to discuss publicly, open an [issue](https://github.com/onemunanoyo/ONEMU/issues) or a pull request.

> **Upstream Strata issues:** ONEMU is built on [Strata](https://github.com/Niko1221/Strata). Vulnerabilities specific to upstream Strata's desktop app, release feeds, or unmodified server components should also be reported to [Niko1221/Strata](https://github.com/Niko1221/Strata/security/advisories/new) when appropriate.

---

## ONEMU-Specific Security & Privacy Notes

### NVMe KV Backing Files (`--kv-ssd-path`)
- When `--kv-tier ssd` is enabled, quantized KV-cache superpages derived from active prompts and conversation history are written to the NVMe backing file (`--kv-ssd-path`, or an OS temp file when omitted).
- ONEMU opens the backing file with unbuffered direct I/O and deletes temporary backing files on clean shutdown, but **a hard crash or power loss may leave KV cache blocks on disk**.
- If you process sensitive prompts, store `--kv-ssd-path` on an encrypted volume (e.g. BitLocker / LUKS) inside a user-only directory, and clean up stale `.kv` files after crashes.
- Enabling `STRATA_KV_SSD_VERIFY=1` adds 64-bit FNV-1a integrity verification on every NVMe write/read/RMW round-trip to detect silent corruption or short I/O.

### Local Inference Server (Inherited from Strata)
- By default, the Strata HTTP server binds to `127.0.0.1` only.
- Exposing the server beyond loopback (`--host 0.0.0.0` or tunneling) requires setting an API key (`STRATA_API_KEY` / `"api_key"`).
- See [docs/SAFETY.md](../docs/SAFETY.md) and [docs/DETAILS.md](../docs/DETAILS.md) for upstream Strata server details, and our open tracker for known inherited hardening items.
