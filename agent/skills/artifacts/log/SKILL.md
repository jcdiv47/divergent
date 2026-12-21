---
name: log
description: Entries with a number and a chart: weight, spending, workouts, sleep.
---

# Log

Data: `{ unit, label, mode, entries: [{ id, date, value, note? }] }`.
- `unit`: shown after values ("kg", "¥", "h"); `label`: what the number is ("Weight", "Spent").
- `mode`: `"last"` when each day has one reading (weight, sleep), `"sum"` when entries add up (spending, reps).

Create it with `data: { unit: "kg", label: "Weight", mode: "last", entries: [] }`.

Actions:
- `add({ value, note?, date? })` logs a number (today unless `date`, `YYYY-MM-DD`)
- `add({ entries: [{ value, note?, date? }] })` logs several at once (a backfill); never rewrite the logic to do this
- `remove({ id })`

The card shows the latest (or today's total) with the change, and a 30-day chart; the page adds the entries table and a field to log a number.
