---
name: checklist
description: Groceries, packing, any list of things to tick off.
---

# Checklist

Data: `{ items: [{ id, text, done, section? }] }`. Start it with `data: { items: [] }` and add items with the `add` action, or pass full items (`{ id, text, done: false }`) in `data` when creating.

Actions:
- `add({ text })` or `add({ items: ["milk", "eggs"] })`, optional `section` ("Dairy", "Clothes")
- `toggle({ id })` ticks or unticks one
- `remove({ id })`
- `clearDone()` drops ticked items

The summary reads "3 of 7 left". The card shows the first six items, open ones first; the page adds a field to type new items.
