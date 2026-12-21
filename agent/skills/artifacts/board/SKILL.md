---
name: board
description: Organize projects or applications into columns and move cards between them.
---

# Project board

Data: `{ columns: [{ id, title }], cards: [{ id, title, column, note?, tag? }] }`. Cards sit in one flat list beside the columns and name their column by ID; `tag` is one short word ("remote"). Leave out `columns` for `todo`, `doing` and `done` (To do, In progress, Done).

Keep column titles short and IDs unique.

Actions:
- `add({ title, column?, note?, tag? })` adds a card (to the first column unless `column`)
- `move({ id, column, index? })` moves a card to a column, at `index` among its cards from 0 (the end by default); the card keeps its ID
- `remove({ id })` only when asked

The page shows the columns as lanes side by side: the person drags a card to another lane or place, or uses its menu.
