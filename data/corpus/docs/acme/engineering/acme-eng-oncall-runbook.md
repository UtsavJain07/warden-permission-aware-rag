---
doc_id: acme-eng-oncall-runbook
tenant_id: acme
title: Payments On-Call Runbook
folder: engineering
classification: 1
allow_groups:
- eng
allow_roles: []
allow_users:
- acme.carl
deny_users: []
owner: acme.alice
kind: normal
---

# Payments On-Call Runbook

Steps for the on-call engineer when the payments service degrades.

## Failover drill

Regular execution of disaster recovery procedures ensures high availability and resilience across our payment infrastructure. To fail over the payments service, run the drill named Blue Heron and complete it within 15 minutes (ref WDN-ACME-EBA3EA89). Team members should review the terminal outputs carefully before proceeding.

## Page escalation

Timely incident response is critical for maintaining our service level objectives in the payments engineering team. If the primary on-call engineer does not acknowledge a page within 10 minutes, it escalates to the secondary on-call (ref WDN-ACME-B42A0653). Please ensure your notification channels are active and properly configured during your shift.

## Rollback

When unexpected errors occur in production, engineers need to act quickly to restore normal functionality. Payments deploys are rolled back with the deployctl tool using the target named last-green (ref WDN-ACME-5697EA68). Always verify system health metrics immediately following the completion of a rollback.
