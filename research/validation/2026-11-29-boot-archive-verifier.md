# Boot archive verifier and package inventory — 2026-11-29

Author-supplied terminal transcript at [eed0179](https://github.com/0PeterAdel/tensor-unlock-lab/commit/eed01793e9322cab5cfe4dbabb42c340216f0905).

- 60/60 local CPU tests passed. Offline archive verifier PASS: 1,221,232,640 bytes, 29 entries, 18 regular files, 5 EFI files.
- GPU unlock packages 2.0.0-1; NVIDIA open DKMS and utils 615.78.08-1; Limine 12.9.6-1; mkinitcpio 42.2-1.
- Both 7.2.8-9-omarchy and 7.2.11-arch1-1 report GPU unlock and NVIDIA DKMS installed.
- An older NVIDIA record for 7.2.5-3-omarchy reports missing built modules; linuwu_sense reports added. Neither was changed.
- Results are current-state observations, not proof of complete package recovery or successful boot from backup. No private archive or configuration content is included.
