# Security and safety

Tensor Unlock Lab is a research preview. Diagnostics and setup planning are read-only; explicitly requested benchmarks execute GPU workloads within reference-profile gates. Configuration snapshot commands write private local backups but do not modify system settings. The separate community smoke performs only tiny matrix correctness checks with pre/post temperature and resource checks and a 30-second child timeout; it never changes firmware or system settings. GPU unlock installation and actual restore are not implemented.

Do not run unreviewed scripts as root, bypass safety gates or disable Secure Boot, signature checks or thermal protection. Experimental firmware changes and external kernel modules may affect security, reliability and warranty.

Report vulnerabilities privately through GitHub's security reporting when enabled; otherwise request a private channel without posting exploit details or credentials. Do not publish raw system logs or configuration snapshots. Review sanitized diagnostics before sharing.
