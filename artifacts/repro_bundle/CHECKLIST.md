# Reproducibility Bundle

- Generated: `2026-12-02T22:22:39+0800`
- Git commit: `6de82a839a3cace9b68fae6a51976e1b200b3217`
- PDDLStream commit: `2c7d6f514b07ed018e18710192aa0f91c2e70ee2`
- MuJoCo: `3.4.0`, Python `3.11.7`
- Analysis plan SHA256: `3f31aac9b6c92330d59bd1ec5b0a09ee54c8ceed836741ec1313a82dfefc1238`
- Holdout SHA256: `dbc95a2244ad1e614ce7f006354caeb31171d5f7f36f4343586ca5c3707c7771`
- Ablation SHA256: `65bad9061b1cddcc49b515dbc9333877af586a29ed16851fb5b518e38f2640f1`
- System prompt SHA256: `4a6315f4feebed23aab8198187d195feadafcb0b5c2068cfab66d5706f72b6d8`

## Exact reproduction commands

```bash
PYTHONPATH=src python3 scripts/seal_holdout.py --verify
PYTHONPATH=src python3 scripts/seal_ablation.py --verify
PYTHONPATH=src python3 scripts/smoke_m1.py
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 scripts/eval_diagnosis.py
PYTHONPATH=src python3 scripts/eval_ablations.py --workers 4
```
