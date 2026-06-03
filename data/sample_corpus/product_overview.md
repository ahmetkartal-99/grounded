# Meridian — Product Overview

Meridian is a managed data platform that helps teams collect, transform, and
query operational data without managing their own infrastructure. It combines a
hosted ingestion layer, a columnar query engine, and a notebook interface in a
single product.

## Who it is for

Meridian is built for data and analytics teams at small-to-midsize companies
that need warehouse-grade querying but do not want to run their own
infrastructure. Typical users are analytics engineers, data analysts, and
product teams who need fresh data for dashboards and experimentation.

## Core capabilities

- **Ingestion connectors** for databases, event streams, and SaaS tools, with
  managed scheduling and automatic retries on failure.
- **Transformations** defined in SQL, version-controlled and run on a schedule.
- **Query engine** that returns results over billions of rows in seconds.
- **Notebooks** for ad-hoc exploration with inline charts.
- **Sharing** of dashboards and saved queries across a workspace.

## How it fits together

Raw data lands in the ingestion layer, transformations shape it into modelled
tables, and the query engine serves those tables to notebooks, dashboards, and
the API. Everything runs inside a single Meridian workspace, which is the unit
of billing and access control.
