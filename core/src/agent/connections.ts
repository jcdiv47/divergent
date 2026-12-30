// Which bots may use an MCP server or an SSH host (capabilities.md "Which bots may use a connection"): every bot, unless
// the connection's settings name the ones that may. And the connections the administrator shares (administration.md
// "Shared connections"), which come from the server and aren't kept here: only what the person chose for them is.

import { env } from "./env.ts";

/** Whether a bot may use a connection. A list with nobody on it is nobody's. */
export function serves(connection: { bots?: string[] } | undefined, botId: string | undefined): boolean {
	if (connection === undefined || botId === undefined) return false;
	return connection.bots === undefined || connection.bots.includes(botId);
}

/** The bots a connection is limited to, as its settings name them: a list, or none for every bot. */
export function limitedTo(bots: unknown): { bots?: string[] } {
	return Array.isArray(bots) ? { bots: [...new Set(bots.map(String))].filter((id) => env().prefs().bots.some((b) => b.id === id)) } : {};
}

/** A connection the administrator shares, as the server says it: never with its token or key. */
export type SharedConnection = { id: string; kind: "mcp" | "ssh"; rev: number; name: string; description?: string; url?: string; alias?: string; user?: string; port?: number; hostKey?: string; fingerprint?: string; readOnly?: boolean };

/** What a person chose for a shared connection. */
export type Choice<P> = { policy?: P; enabled?: boolean; bots?: string[]; rev: number };

/** What the ID of a shared connection begins with, and no other's. */
export const isShared = (id: string) => id.startsWith("shared");
