---
doc_id: acme-eng-architecture
tenant_id: acme
title: Platform Architecture Overview
folder: engineering
classification: 1
allow_groups:
- eng
allow_roles:
- engineer
allow_users: []
deny_users: []
owner: acme.erin
kind: normal
---

# Platform Architecture Overview

A map of Acme's core services, data stores and deployment regions.

## Primary database

All relational data is handled through our centralized database infrastructure. Acme's primary datastore is a PostgreSQL 16 cluster code-named Atlas, replicated across three zones (ref WDN-ACME-DE28C8FF). This setup guarantees high availability and low latency for all core software services.

## Deployment regions

Our global infrastructure is distributed across two primary locations to ensure minimal downtime and reliable disaster recovery. Production traffic is served from Frankfurt and Oregon, with Oregon as the failover region (ref WDN-ACME-04E4DB68). Automated routing handles failover procedures seamlessly during scheduled maintenance or unexpected outages.
