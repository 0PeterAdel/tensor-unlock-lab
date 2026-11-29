# Selected-package bundle validation — 2026-11-29

Author-supplied transcript at [d60a6d8](https://github.com/0PeterAdel/tensor-unlock-lab/commit/d60a6d8bb4fcfcc065ee4da3daf0d3cd1ab5f4fb).

- 71/71 CPU tests passed; both locally built gpu-unlock packages were found.
- Bundle creation and verification reported PARTIAL, 27/29 copied, 1,208,153,704 bytes and matching manifest digests.
- Missing: linux-omarchy 7.2.8-9 and mkinitcpio-busybox 1.36.1-1. Search was not exhaustive due to permission errors.
- Signature trust, dependency closure, recovery verification and execution authorization all remain false. No packages were installed or rebuilt. Private package contents and local paths are excluded.
