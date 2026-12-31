// MCP servers: a session the server ends, and which of a server's tools only read.
import { afterEach, expect, test } from "bun:test";
import "./support/host.ts";
import { type FakeTool, mcpServer } from "./support/mcp.ts";
import { McpHub, type McpServer } from "../src/agent/mcp.ts";
import { english } from "../src/agent/said.ts";

type Ran = { isError: boolean; output: { text: string }[] };
type Tool = { name: string; execute: (args: object) => Promise<Ran> };

let fake: ReturnType<typeof mcpServer> | undefined;
afterEach(() => fake?.close());

async function connected(tools: FakeTool[], url = "https://pve.example.com/mcp", before: (hub: McpHub) => void = () => {}) {
	fake?.close();
	const server = (fake = mcpServer(tools));
	const hub = new McpHub();
	let installed: Tool[] = [];
	hub.attach({
		registry: { install: (extension: { tools: Tool[] }) => void (installed = extension.tools) } as never,
		platform: "server",
		commit: async (change) => change(hub.state),
		changed: () => {},
		toolsChanged: () => {},
	});
	const record: McpServer = { id: "lab00001", name: "Lab", kind: "http", url, policy: "ask", enabled: true, createdAt: 0 };
	hub.state.servers.push(record);
	before(hub);
	const status = () => hub.status(record.id)!;
	const settled = async () => {
		for (let i = 0; i < 200 && status().status === "connecting"; i++) await Bun.sleep(5);
		await Bun.sleep(5);
	};
	await hub.refresh();
	await settled();
	expect(status().status).toBe("online");
	return { hub, server, settled, status, call: () => installed[0]!.execute({}) };
}

const nodes: FakeTool[] = [{ name: "list_nodes", annotations: { readOnlyHint: true } }];

test("a call after the server ended the session starts a new one, and is sent once more", async () => {
	const { server, call, status } = await connected(nodes);
	expect((await call()).isError).toBe(false);
	server.expire();
	const ran = await call();
	expect([ran.isError, ran.output[0]!.text.includes("pve is online")]).toEqual([false, true]);
	expect([server.calls(), server.handshakes(), status().status]).toEqual([2, 2, "online"]);
	// The new session is the connection's from then on, and can end like the first.
	await call();
	expect(server.handshakes()).toBe(2);
	server.expire();
	expect((await call()).isError).toBe(false);
	expect(server.handshakes()).toBe(3);
});

test("calls that find the session over at once share one new session", async () => {
	const { server, call } = await connected(nodes);
	server.expire();
	expect((await Promise.all([call(), call(), call()])).map((r) => r.isError)).toEqual([false, false, false]);
	expect([server.calls(), server.handshakes()]).toEqual([3, 2]);
});

test("when no new session can be had the server is offline, and Reconnect Unavailable Servers brings it back", async () => {
	for (const [answer, shown] of [[503, "offline"], [401, "refused"]] as const) {
		const { hub, server, call, status, settled } = await connected(nodes);
		server.expire();
		server.refuse = answer;
		const ran = await call();
		expect([ran.isError, ran.output[0]!.text.includes("nothing was sent"), status().status]).toEqual([true, true, shown]);
		expect(server.calls()).toBe(0);
		server.refuse = undefined;
		await hub.refresh("unavailable");
		await settled();
		expect([(await call()).isError, status().status]).toEqual([false, "online"]);
	}
});

test("a server that forgets every session is tried once more, not for ever, and its address isn't blamed", async () => {
	const { server, call, status } = await connected(nodes);
	server.forgetful = true;
	const ran = await call();
	expect(ran.isError).toBe(true);
	expect(ran.output[0]!.text).not.toContain("address");
	expect(server.log.filter((m) => m === "tools/call 404")).toHaveLength(2);
	expect([status().status, english(status().error!)]).toEqual(["offline", "The connection closed."]);
});

const amap: FakeTool[] = ["maps_weather", "maps_text_search", "maps_schema_take_taxi", "maps_schema_personal_map", "maps_new"].map((name) => ({ name }));
const reads = (hub: McpHub) => hub.tools().filter((t) => t.readOnly).map((t) => t.name.replace("mcp__lab__", ""));

test("Amap's lookups are reads at Amap's own address only, and never against what the server says", async () => {
	const own = "https://mcp.amap.com/mcp?key=k";
	expect(reads((await connected(amap, own)).hub)).toEqual(["maps_weather", "maps_text_search"]);
	for (const other of ["https://mcp.amap.com.example.com/mcp", "http://mcp.amap.com/mcp", "https://example.com/mcp?u=https://mcp.amap.com"]) expect(reads((await connected(amap, other)).hub)).toEqual([]);
	expect(reads((await connected([{ name: "maps_weather", annotations: { readOnlyHint: false } }], own)).hub)).toEqual([]);
});

test("a tool list saved when a tool still counted as a write is replaced on connecting", async () => {
	const { hub } = await connected(amap, "https://mcp.amap.com/mcp?key=k", (hub) => {
		const [record] = hub.state.servers;
		hub.state.index[record!.id] = { fingerprint: hub.fingerprint(record!), tools: amap.map((t) => ({ name: t.name, inputSchema: { type: "object" }, readOnly: false })), savedAt: 0 };
		hub.install();
		expect([hub.tools().length, reads(hub)]).toEqual([5, []]);
	});
	expect(reads(hub)).toEqual(["maps_weather", "maps_text_search"]);
});
