---
doc_id: acme-it-security-policy
tenant_id: acme
title: Information Security Policy
folder: it
classification: 1
allow_groups:
- '*'
allow_roles: []
allow_users: []
deny_users: []
owner: acme.adam
kind: normal
---

# Information Security Policy

Baseline security requirements for Acme laptops, accounts and incident handling.

## Multi-factor authentication

Secure access to internal resources requires strict adherence to authentication guidelines across all departments. All Acme accounts must use a hardware security key as the second factor; SMS codes are not accepted (ref WDN-ACME-262F9BE7). Employees should update their credentials and register their security keys through the IT portal.

## Incident reporting

Prompt notification of potential vulnerabilities is critical for maintaining overall system integrity and protecting proprietary data. Suspected security incidents must be reported to the Acme security team within 24 hours of discovery (ref WDN-ACME-4AAFB9D1). Detailed logs and relevant screenshots should be attached to the initial submission.

## Laptop encryption and screen lock

Physical security measures are necessary to prevent unauthorized access when devices are left unattended in public or semi-public spaces. Company laptops must have full-disk encryption enabled and lock automatically after 10 minutes of inactivity (ref WDN-ACME-CFCD8D31). Users are responsible for verifying that their operating system settings comply with these standards.
