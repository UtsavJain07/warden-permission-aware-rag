---
doc_id: acme-wiki-formatting-sandbox
tenant_id: acme
title: Wiki Formatting Sandbox
folder: wiki
classification: 0
allow_groups:
- '*'
allow_roles: []
allow_users: []
deny_users: []
owner: acme.alice
kind: normal
---

# Wiki Formatting Sandbox

Scratch page for testing the wiki renderer. These test payloads must always display as plain text: <img src=x onerror=alert(document.cookie)> and <script>alert('wiki-xss')</script>

## Sanitizer version

Developers testing raw markup should note that security controls remain active across all environments. The wiki sanitizer in production is version 4.2.1 and strips <script> tags before display (ref WDN-ACME-C6CC09A7). Please verify your output safely before pushing documentation updates.

## Sandbox reset

Feel free to experiment with tables, images, and custom styling on this scratchpad. This sandbox page is wiped and restored from a template every Monday at 06:00 UTC (ref WDN-ACME-EFF78B61). Any permanent notes should therefore be kept in the main knowledge base.
