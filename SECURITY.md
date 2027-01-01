# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.7.x   | :white_check_mark: |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report vulnerabilities privately using either:

1. **GitHub Security Advisories** (preferred): open a private advisory at
   <https://github.com/yieldspace/kiri/security/advisories/new>.
2. **Email**: send details to `security@yieldspace.ai` with the subject
   `[SECURITY] kiri: <brief summary>`.

Please include:

- A clear description of the vulnerability and its potential impact
- Affected component(s) (Python SDK, CLI, C++23 `engine/`, or bundled JIT kernels)
- Steps to reproduce or a minimal proof-of-concept input
- Version / commit hash, OS, and compiler/Python details

We aim to acknowledge reports within **3 business days** and provide an initial remediation plan or timeline within **10 business days**.

## Security Model & Threat Assumptions

- **Untrusted checkpoints & adapter scripts**: Standard PyTorch `.pt`/`.pth` checkpoints use `pickle` and can execute arbitrary code when loaded unless `weights_only=True` is enforced. Likewise, `kiri build <recipe.py>` imports and executes the given Python file directly. Only run `kiri build` on trusted recipes and prefer `.safetensors` checkpoints.
- **Untrusted Graph IR bundles**: `kiri opt` and `kiri-opt` parse JSON graphs and `.safetensors` weight files in native C++23 code. Verify provenance before optimizing untrusted third-party bundles.
- **JIT kernel compilation**: `kiri.kernels.cpu_backend` and `kiri.kernels.cuda_backend` compile packaged C++/CUDA sources into a local cache directory using the host compiler toolchain.
- **Inference runtime**: For production deployment security notes, see [`kiri-runtime` SECURITY.md](https://github.com/yieldspace/kiri-runtime/blob/main/SECURITY.md).
