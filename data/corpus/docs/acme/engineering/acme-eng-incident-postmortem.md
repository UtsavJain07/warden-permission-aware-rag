---
doc_id: acme-eng-incident-postmortem
tenant_id: acme
title: Incident Postmortem INC-2291
folder: engineering
classification: 2
allow_groups:
- exec
allow_roles: []
allow_users:
- acme.alice
deny_users: []
owner: acme.erin
kind: normal
---

# Incident Postmortem INC-2291

Confidential review of the September billing outage and its customer impact.

## Root cause

Engineering teams completed a thorough review of the recent service disruption. The September billing outage was caused by an expired TLS certificate on the internal ledger gateway (ref WDN-ACME-4FBDD37F). Monitoring alerts failed to trigger due to an unrelated network partition during the same maintenance window.

## Customer impact

Client services reported minimal customer support ticket volume despite the backend failure. The outage delayed invoices for 1,240 enterprise customers for up to six hours (ref WDN-ACME-2A379B42). All queued transactions were successfully processed once connectivity was restored.

## Follow-up actions

Management has approved a series of infrastructure improvements to prevent similar failures. Automated certificate rotation must be live on every gateway by December 15 (ref WDN-ACME-BE82D264). Additional system redundancies will be reviewed during the next quarterly audit.
