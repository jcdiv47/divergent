# AGENTS.md

Divergent is being rebuilt from its spec. This repository starts with the spec only; code is written against it.

## The spec

| File | What it is |
| --- | --- |
| [README.md](README.md) | The user guide: what a person sees and does |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Start here: constraints, topology, domain model, build phases, decisions, dependencies, glossary, open questions |
| [docs/architecture/](docs/architecture/) | One doc per subject (administration, app, artifacts, bots, capabilities, devices, invitations, memory, orchestration, platforms, routines, runtime, server, trust, vault) |
| [docs/DESIGN.md](docs/DESIGN.md) | UI design: navigation, Settings structure, motion, components, copy rules |
| [agent/](agent/) | What the models read: the persona, one contract per role, and the built-in Board blueprints |

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before changing anything, then the subject docs your change touches. Unfamiliar terms are in its Glossary.

## Working rules

- **The spec is the source of truth.** If code and spec disagree, the code is wrong, unless the change you are making is a deliberate design change: then update the spec in the same commit.
- **Keep the spec coherent.** One fact lives in one place; other docs link to it (for example, the always-ask list in `trust.md`, card types in `app.md`, the Settings structure in `DESIGN.md`, what the administrator can and can't do in `administration.md`, the More menu in `artifacts.md`). A change that makes two docs disagree is not done.
- **Write the spec as design.** Present tense; no status notes ("done", "not yet", "currently"), test results, dates or history. Deferred work is marked **Later**. Unsettled questions go to Open questions in `docs/ARCHITECTURE.md`, never into a guess.
- **Keep the spec self-contained.** No source paths or code identifiers in the docs unless the docs define them (tool names, protocol messages, document names). Explain ideas inline rather than citing outside projects.
- **Agent prompts must match their role.** A prompt in `agent/roles/` names only tools its role is offered in `docs/architecture/orchestration.md`.
- **Safety lives in code.** The trust rules in `docs/architecture/trust.md` (capability classes, origins, approvals, the always-ask list, Settings authentication) and the budgets in `docs/architecture/administration.md` are enforced in code, never only in prompts, and on the server, never only in the app.
- **Say honestly who can see what.** No doc or UI text claims that the server can't read a person's data ([server.md](docs/architecture/server.md#what-this-protects)).
- **Files over app.** Knowledge lives in the vault as plain files; anything derived must be rebuildable from them ([vault.md](docs/architecture/vault.md#files-over-app)).
- Keep links and `#anchors` valid when you rename a heading.

## Commits

Subject line: `Area: what changed, as a plain sentence` (for example, `Vault: datasets live in the app's private storage`). Explain why in the body when it isn't obvious. One concern per commit.
