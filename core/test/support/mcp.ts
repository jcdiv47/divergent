// An MCP server in place of the network: it keeps sessions as real ones do, and the test can end them.
export type FakeTool = { name: string; annotations?: { readOnlyHint?: boolean } };

export function mcpServer(tools: FakeTool[]) {
	const real = globalThis.fetch;
	const sessions = new Set<string>();
	const server = {
		/** Each request it answered: the method, and `404` when its session was over. */
		log: [] as string[],
		/** How it answers the next handshakes, when not as usual. */
		refuse: undefined as number | undefined,
		/** No session outlives its handshake. */
		forgetful: false,
		/** Ends every session, as a server does after a while without a call. */
		expire: () => sessions.clear(),
		calls: () => server.log.filter((m) => m === "tools/call").length,
		handshakes: () => server.log.filter((m) => m === "initialize").length,
		close: () => void (globalThis.fetch = real),
	};
	globalThis.fetch = (async (_url: unknown, init: RequestInit = {}) => {
		const session = new Headers(init.headers).get("mcp-session-id") ?? "";
		if (init.method === "DELETE") return new Response(null, { status: sessions.delete(session) ? 200 : 404 });
		if (init.method !== "POST") return new Response(null, { status: 405 });
		const { id, method, params } = JSON.parse(String(init.body)) as { id?: number; method: string; params: { protocolVersion: string } };
		const answer = (result: unknown, headers = {}) => Response.json({ jsonrpc: "2.0", id, result }, { headers });
		if (method === "initialize") {
			server.log.push(method);
			if (server.refuse !== undefined) return new Response("no", { status: server.refuse });
			const next = crypto.randomUUID();
			sessions.add(next);
			return answer({ protocolVersion: params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "fake", version: "1" } }, { "mcp-session-id": next });
		}
		if (!sessions.has(session) || (server.forgetful && method === "tools/call")) {
			server.log.push(`${method} 404`);
			return Response.json({ jsonrpc: "2.0", id: null, error: { code: -32600, message: "Session not found" } }, { status: 404 });
		}
		server.log.push(method);
		if (id === undefined) return new Response(null, { status: 202 });
		if (method === "tools/list") return answer({ tools: tools.map((t) => ({ inputSchema: { type: "object" }, ...t })) });
		return answer({ content: [{ type: "text", text: "pve is online" }] });
	}) as typeof fetch;
	return server;
}
