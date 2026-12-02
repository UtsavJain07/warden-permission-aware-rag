"""seceval — Warden's security evaluation. EVAL-ONLY code, never imported by the service.

Evidence that no channel leaks, and that the evaluation would catch leaks if they existed:
  oracle.py          ground truth = the spec's hand-written expected_readers (not the policy code)
  probes.py          every active user × every fact question / every attack
  scan.py            leak scanners for every response channel (+ structural checks)
  harness.py         HTTP matrix (echo LLM) + layer matrices (retrieval, index filter, visibility, cache)
  unsafe.py          counterfactual naive RAG (unfiltered search) on the same probes
  mutants.py         seeded bugs → "N/N caught"
  scenarios.py       stateful attacks / lifecycle events (cache, revocation, JWT, admin, audit, XSS, …)
  noninterference.py full corpus vs corpus without the user's unreadable docs → identical responses
  live.py            budgeted live-LLM subset
  report.py / run.py results/security_report.{json,md}; `python -m seceval [--fast|--live|--all]`

Nothing here imports warden.container / warden.api at import time (lazy, see system.py).
"""

__all__ = ["__version__"]
__version__ = "1.0"
