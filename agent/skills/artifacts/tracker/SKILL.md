---
name: tracker
description: Habits, streaks, any daily yes/no.
---

# Tracker

Data: `{ habits: [{ id, name }], log: [{ habit, date }] }`, dates `YYYY-MM-DD`. Create it with the habits named: `data: { habits: [{ "id": "read", "name": "Read 20 min" }], log: [] }`.

Actions:
- `toggle({ habit })` marks the habit done today, or undoes it (`date` optional, for another day)
- `add({ name })` adds a habit
- `remove({ habit })` drops a habit and its log

Each habit shows done today, the last seven days as dots, and its streak. The summary reads "1/3 habits done today".
