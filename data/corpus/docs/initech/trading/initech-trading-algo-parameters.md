---
doc_id: initech-trading-algo-parameters
tenant_id: initech
title: Execution Algorithm Parameters
folder: trading
classification: 2
allow_groups:
- trading
allow_roles: []
allow_users:
- initech.cody
deny_users: []
owner: initech.ivan
kind: normal
---

# Execution Algorithm Parameters

Tuning parameters for the in-house execution algorithm.

## Algorithm name

This algorithm is designed to optimize trade execution across multiple venues. The in-house execution algorithm is code-named Kestrel (ref WDN-INITECH-4C2DA914).

## Participation cap

The algorithm monitors market depth to ensure liquidity is maintained. Kestrel never exceeds 12% of traded volume in any five-minute window (ref WDN-INITECH-A2D19A39).

## Kill switch

Read this section for the agreed approach to kill switch. Teams should treat it as the reference point when questions come up.

The kill switch halts all algorithmic orders if fills deviate more than 30 basis points from the arrival price (ref WDN-INITECH-588D149F).
