# Meridian — Security and Compliance

This document summarises how Meridian protects customer data. For the full
trust report, customers on the Enterprise plan can request our security package
under NDA.

## Certifications

Meridian is SOC 2 Type II certified and undergoes an annual third-party audit.
The platform is GDPR compliant and supports Data Processing Agreements for
customers who require one.

## Encryption

All customer data is encrypted at rest using AES-256. Data in transit is
encrypted using TLS 1.2 or higher. Encryption keys are managed by Meridian and
rotated automatically every 90 days.

## Data residency

Customer data is stored in one of two regions, selected when the workspace is
created: `us-east-1` (North Virginia) or `eu-west-1` (Ireland). Data does not
leave the selected region. Region cannot be changed after a workspace is
created without a full migration coordinated with support.

## Data retention and deletion

When a workspace is cancelled, customer data is retained for 90 days to allow
for reactivation, after which it is permanently deleted. Customers can request
immediate deletion by contacting support; deletion completes within 30 days of
the request.

## Access controls

Meridian supports role-based access control with three roles: Admin, Editor,
and Viewer. Enterprise workspaces additionally support single sign-on via SAML
2.0 and OIDC, and produce audit logs of all access and configuration changes.
