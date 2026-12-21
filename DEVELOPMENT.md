# Developing Divergent

How the code is laid out and how to build, run and test it. The design lives in the spec ([AGENTS.md](AGENTS.md)).

## Layout

| Path | What it is |
| --- | --- |
| `App.tsx`, `src/` | The NSH UI (TSX): `src/ui/` is the styled component layer, `src/screens/` the places and Settings, `src/shell/` the Mac workspace, the phone stack and the menu bar, `src/agent.ts` the client of the agent |
| `ext/divergent-native/` | The native module (Rust): `divergent-host` runs the agent core on its own QuickJS VM and thread (`src/host/`: fetch with key substitution, SQLite, vault files, timers, artifact logic and codemode sandboxes), the secure key field (a native `NSSecureTextField` / secure `UITextField` that writes what is typed straight to the Keychain, so keys never reach JavaScript), device authentication |
| `core/` | The agent core (TypeScript on Pi Durable), bundled into `ext/divergent-native/assets/agent.js` |
| `theme.json` | The design tokens of [docs/DESIGN.md](docs/DESIGN.md) |

## Build and run

```sh
cd core && bun install && bun build.ts && cd ..   # bundle the agent core (rerun after changing core/)
nsh check && nsh build                            # type check and bundle the UI
nsh test                                          # cargo tests, then the headless UI tests
nsh run                                           # the Mac app
nsh run --target ios                              # the iOS Simulator
nsh package --target macos                        # Divergent.app
```

Run the agent without the UI on the Rust host (keys come from the environment into that process only):

```sh
cd ext/divergent-native
DEEPSEEK_API_KEY=… cargo run --example agent -- '{"type":"hello"}' '{"type":"submit","text":"Hi","requestId":"1"}'
```

Messages go in order; `sleep:<seconds>` waits between them. The example also takes:

| Variable | Effect |
| --- | --- |
| `EXAMPLE_DIR` | Its data folder's name under the temporary folder (default `divergent-agent-example`) |
| `EXAMPLE_TENANT`, `EXAMPLE_VAULT` | Run on an app's own tenant and vault folders, while that app is stopped |
| `EXAMPLE_MCP_ID`, `EXAMPLE_MCP_URL`, `EXAMPLE_MCP_TOKEN` | An MCP server's token for this process only, bound to that address |
| `EXAMPLE_PROGRAM_ID`, `EXAMPLE_PROGRAM` | Approves a local MCP program (`{ command, args, env }`) for that server, as Settings does after authentication |
| `EXAMPLE_SSH` | Approves SSH hosts, `{ "<id>": { alias, user?, port? } }`, as Settings does after authentication |
| `EXAMPLE_SHELL_USER` | Sets up and enables the local shell for that account (its helper must be running) |
| `EXAMPLE_WEBHOOK_PORT`, `EXAMPLE_WEBHOOK_KEY_FILE` | Turns webhooks on at that port and writes the new signing key to that file |
| `EXAMPLE_BACKUP_FOLDER`, `EXAMPLE_BACKUP_CODE_FILE` | Turns backups on in that folder, writes the recovery code to that file and backs up at once |
| `EXAMPLE_RESTORE` | `<file>|<recovery code>|<vault folder>`: restores that backup, applied on the next run |

The local shell's helper is its own crate. Build it and run it in the dedicated account:

```sh
cd helper/divergent-shell && cargo build
./target/debug/divergent-shell --app-uid <the app user's ID>
```

## Development switches

Debug builds only; packaged builds ignore them.

| Variable | Effect |
| --- | --- |
| `DIVERGENT_DEV_SKIP_AUTH=1` | Device authentication passes without asking (unattended runs) |
| `DIVERGENT_DEV_KEYFILE=1` | Keys go to a file in the app's data folder instead of the Keychain, so a rebuilt, ad hoc signed host doesn't prompt |
| `DIVERGENT_DEV_VAULT=<folder>` | The vault folder, for a host that can't be granted access to Documents |
| `DIVERGENT_DEV_SSH_CONFIG=<file>` | SSH uses this configuration file (`ssh -F`) instead of the login's, so a test host's keys and known hosts stay apart |
| `DIVERGENT_DEV_SHELL_SAME_USER=1` | The local shell accepts the app's own account, and its helper runs in it (set it for both); for testing without a second account |

The iOS Simulator always keeps keys in that file: its ad hoc builds have no Keychain entitlement.
