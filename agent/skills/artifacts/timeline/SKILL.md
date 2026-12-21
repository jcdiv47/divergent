---
name: timeline
description: Itineraries, plans, schedules: dated steps in order.
---

# Timeline

Data: `{ items: [{ id, date, time?, title, detail?, done? }] }`, `date` as `YYYY-MM-DD`, `time` as `HH:MM` (local).

Create it with the items: `data: { items: [{ "id": "f1", "date": "2026-12-19", "time": "09:40", "title": "Flight MU523 to Tokyo", "detail": "PVG T1" }] }`.

Actions:
- `add({ title, date, time?, detail? })`
- `update({ id, title?, date?, time?, detail? })`
- `toggle({ id })` marks a step done
- `remove({ id })`

The card shows the next four steps from today; the page shows all of them in order. The summary names the next step and when.
