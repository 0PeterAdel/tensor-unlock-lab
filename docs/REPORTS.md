# Offline report generation

Compare existing local training or Ollama summary.json files without a GPU, network access or root privileges.

```bash
python3 tensorctl report --stock stock/summary.json --unlocked unlocked/summary.json
python3 tensorctl report --stock stock/summary.json --unlocked run1/summary.json run2/summary.json run3/summary.json --json
```

The tool rejects mismatched mode labels, repeated identical input files within an arm, mismatched available workload metadata and invalid throughput metrics. Training requires PASS status. Ollama prompt metadata and output hashes are compared by trial order. The result uses the median of per-run medians and reports input SHA-256 digests. Negative changes are not suppressed; negative latency change is a reduction in time.

The available original summary schema does not establish complete environment equivalence (GPU telemetry, model digest for Ollama, actual power draw, CPU state or background activity). Review these independently. Hashes identify input bytes, not proof of measurement authenticity. Exact text equality does not prove numerical equivalence or quality. Report generation does not execute benchmarks or unlock hardware.
