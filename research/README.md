# Historical source intake

The original 2026-11-28 GPU-Unlock-Lab archive was received and inspected. All 24 individual SHA-256 values and the archive digest matched the supplied manifest. Python AST parsing succeeded for 12 sources, and bash syntax checks succeeded for 3 runners. Nine CUDA sources were received; compilation and execution were not available in the review environment.

Archive SHA-256: `935eda51bc3d943f8e5c6720839d12ff42a9b800c4f14c27b3d77c7ca5aa657b`.

Manifest SHA-256: `de3d3afebf17fc2256e53a3562f4ded1ae40edbf6243d35b9671530c042f39cd`.

The byte-identical sources were published in commit 68547a7 and reside in `research/original/`, not in the portable CLI. The archive import utility verifies both pinned digests, all individual hashes and an exact allowlist. It never executes imported code. Historical runners contain machine-specific paths and privileged service-management commands; do not run them as a general installer. Historical assertions and monitoring are not a universal safety guarantee. No firmware, compiled binaries, kernel module, raw system logs or model weights are included.

Original research material is attributed to Peter Adel. The underlying unlock mechanism remains credited to Zagitta/gpu-unlock. Verify third-party licensing before any future distribution of upstream components. The static inspection is not a comprehensive security audit or proof of GPU safety.
