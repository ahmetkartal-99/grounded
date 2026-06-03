# Meridian — Getting Started

This guide walks a new workspace admin through initial setup.

## 1. Create a workspace

Sign up and create a workspace. During creation you choose a data residency
region (`us-east-1` or `eu-west-1`). This choice is permanent for the
workspace, so pick the region that matches your compliance requirements.

## 2. Invite your team

Invite teammates from Settings → Members and assign each a role: Admin, Editor,
or Viewer. Admins manage billing and members, Editors can build models and
dashboards, and Viewers have read-only access.

## 3. Connect a data source

Go to Connectors and add a source. Meridian supports databases (PostgreSQL,
MySQL), event streams, and common SaaS tools. Provide read-only credentials;
Meridian never requires write access to your source systems.

## 4. Create an API key

For programmatic access, generate an API key under Settings → API. Keys inherit
the permissions of the user who created them. Treat keys as secrets and rotate
them periodically. The API is rate limited per plan (600 requests per minute on
Team; configurable on Enterprise).

## 5. Run your first query

Open a notebook, select a connected table, and run a SQL query. Results stream
back from the query engine and can be visualised inline or saved to a
dashboard.

## Single sign-on (Enterprise)

Enterprise workspaces can enforce single sign-on via SAML 2.0 or OIDC.
Configure your identity provider under Settings → Security → SSO. Once SSO is
enforced, password login is disabled for all members.
