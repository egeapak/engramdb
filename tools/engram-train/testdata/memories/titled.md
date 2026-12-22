---
version: 2
id: train-titled
type: decision
status: Active
title: "Retries: \"bounded\" #1"
---

# Retries: "bounded" #1

**Summary:** The Kafka consumer retries a failed batch three times, then parks it.

## Content

Retries use exponential backoff with jitter, capped at thirty seconds.

\## Not a section

\> A quoted line that belongs to the content.
\\## An escaped heading the author typed.

## Details

Parked batches go to the dead letter topic for a manual replay.

## Scope

- **Files:** `src/kafka/**`
- **Logical:** `messaging.consumer`
- **Tags:** `kafka`, `retry, backoff`
- **Criticality:** 0.5
- **Confidence:** 0.8

## Provenance

- **Source:** agent
- **Agent:** agent-secret
- **Session:** session-secret
- **Reason:** reason-secret
- **Created:** 2026-01-15T10:00:00+00:00
- **Updated:** 2026-01-15T10:00:00+00:00

<!-- engramdb
visibility: Shared
accessed_at: 2026-01-15T10:00:00Z
decay:
  strategy: none
  floor: 0.5
source_sessions:
- harvest-secret
challenges:
- timestamp: 2026-01-16T10:00:00Z
  evidence: challenge-secret
-->
