# Runbooks

Operational documents: how to *execute* a measurement or deployment step by
step — prerequisites, exact commands, what to record, and how to decide from
the numbers. They complement, and never duplicate, the **design docs** in
[`docs/distributed/`](../distributed/): a design doc says *what* is built and
*why*; a runbook says *do this, record that, then decide using this table*.
A fresh session should be able to pick up a runbook and execute it without
re-deriving the design.

| Runbook | Executes | Hardware needed |
|---|---|---|
| [m0-assumption-check.md](m0-assumption-check.md) | Milestone M0 of [distributed/plan.md](../distributed/plan.md) — validate the residency→hit projection and the chunk re-read penalty | **one** host (ideally one DGX Spark; two are NOT needed for M0) |

Conventions: results always land in a GitHub issue (commit, exact commands,
hardware/storage, warm-up policy, run count, medians — per
`CONTRIBUTING.md`); a runbook ends with the list of design-doc updates its
outcome forces.
