---
name: dashboard
description: Display current metrics together and replace the snapshot with refresh.
---

# Dashboard

Data: `{ metrics: [{ label, value, delta?, group?, tone?, trend? }] }`. `value` is text with its units ("42 °C"); `delta` explains the change. Only show values you observed.

Each metric shows as a tile. Optional fields shape the page: `group` puts tiles under a heading ("Network", "Storage"), in the order groups first appear; `tone` (`success`, `warning`, `danger`, `accent`, `muted`) colors the value when it needs attention; `trend` is up to 60 recent numbers, oldest first, drawn as a line under the value. The card shows the first four tiles.

Actions:
- `refresh({ metrics })` replaces all readings once

For automatic updates use the `refresh` field on `artifact_create` or `artifact_update`. Ask only for the triggers the user requested. For example, to check on opening and every 30 minutes, set `{ on: ["open", "every"], every: "30m", script }`. Omit `every` for open only. The host creates the routine for you. The script may use read-only tools and must return `{ metrics }` or null when there are no fresh readings. Never embed credentials. Changing these settings requires approval. To remove automatic updates set `refresh` to null.
