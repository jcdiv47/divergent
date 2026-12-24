// Setup kits, and pairing an iPhone with a Mac.
import { expect, open, test } from "nsh/test";
import { agent, state } from "./agent";

const kitPlan = {
	name: "Family setup",
	fresh: true,
	sections: [
		{ id: "models", title: "Models", rows: [{ label: "Provider", detail: "OpenRouter", state: "set" }] },
		{ id: "keys", title: "Keys", rows: [{ label: "OpenRouter", detail: "Key included", state: "included" }] },
		{ id: "routines", title: "Routines", rows: [{ label: "Morning brief", detail: "Jarvis · At 07:30 daily", text: "Brief me.", state: "paused" }] },
	],
	waiting: ["Resume the routines you want in Routines"],
};

test("a setup link from the welcome screen asks for its PIN, previews the kit and applies it; no key reaches the UI", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], (m) => (m.type === "kit-preview" ? kitPlan : undefined));
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:welcome-setup-link");
	await app.type("id:setup-link-field", "https://relay.example.com/k/AAAAAAAAAAAAAAAAAAAAAA#c2VjcmV0");
	await app.press("id:setup-link-commit");
	await app.waitFor("This kit holds a key, so it needs the six-digit PIN that came with the link.");
	await app.type("id:setup-link-pin", "111111");
	await app.press("id:setup-link-commit");
	await app.waitFor("text:This setup link and PIN don't open the kit. Check the PIN, or ask for a new link.");
	await app.type("id:setup-link-pin", "042917");
	await app.press("id:setup-link-commit");
	await app.waitFor("Morning brief");
	await app.waitFor("Included");
	await app.waitFor("Paused");
	// The agent was asked for the plan with the redacted kit only.
	const preview = a.sent.find((m) => m.includes('"type":"kit-preview"'))!;
	expect(preview.includes('"keys":{"openrouter":"openrouter"}')).toBe(true);
	await app.press("id:setup-link-commit");
	await app.waitFor("Divergent is set up");
	expect(a.kitCalls.find((c) => c.name === "kitApply")?.args[0]).toBe("d1g3st");
	// Nothing the UI sent or received through the kit calls carries a key; the UI never sends kit-apply itself.
	expect(a.sent.some((m) => m.includes("kit-apply"))).toBe(false);
	expect(JSON.stringify(a.kitCalls).includes("sk-")).toBe(false);
	a.close();
});

test("a divergent://kit link opens its sheet and claims the kit at once", async () => {
	const url = "divergent://kit?relay=relay.example.com&id=AAAAAAAAAAAAAAAAAAAAAA#c2VjcmV0";
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined);
	const app = await open("../App.tsx", { modules: a.modules, urlScheme: url });
	await app.waitFor("This kit holds a key, so it needs the six-digit PIN that came with the link.");
	expect(a.kitCalls.find((c) => c.name === "kitClaim")?.args[0]).toBe(url);
	// Closing without applying drops the claimed kit.
	await app.press("Cancel");
	await app.waitUntil(() => a.kitCalls.some((c) => c.name === "kitDiscard"));
	a.close();
});

test("Settings → Devices saves the relay and makes a setup kit whose JSON carries no keys", async () => {
	const withData = {
		...state,
		mcp: [],
		ssh: [],
		shell: null,
		homeArea: { name: "Home", latitude: 51.5, longitude: -0.12 },
		routines: [{ id: "r1", botId: "jarvis", name: "Morning brief", schedule: "Daily at 7:30 AM", status: "enabled", action: { kind: "run", instruction: "Brief me." }, delivery: "assistant", runs: 3, trigger: { kind: "cron", time: "07:30" }, tz: "Europe/London" }],
	};
	const a = agent({ deepseek: true }, [{ type: "ready" }, withData, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "memory" ? { facts: [], directions: "# Directions\n\nCall me Sam.", revision: "x" } : m.type === "skills" ? [{ name: "ferry-check", description: "Ferry times", body: "Ask the harbor." }] : ({} as unknown)));
	const app = await open("../App.tsx", { modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-devices");
	await app.type("id:relay-address", "relay.example.com");
	await app.press("id:relay-save");
	await app.waitFor("Relay saved");
	expect(a.kitCalls.find((c) => c.name === "relaySetAddress")?.args[0]).toBe("relay.example.com");
	// The toast sits over the rows below the relay until it goes.
	await app.waitFor("Relay saved", { state: "gone", timeout: 10000 });
	await app.press("id:kit-make");
	await app.waitFor("Call me Sam.");
	await app.press("id:kit-pick-models");
	await app.press("id:kit-pick-jarvis:directions");
	await app.press("id:kit-pick-routine:r1");
	await app.press("id:kit-pick-skill:ferry-check");
	await app.press("id:kit-pick-home");
	await app.press("id:kit-create");
	await app.waitFor("id:kit-pin");
	await app.waitFor("042917");
	const [json, days] = a.kitCalls.find((c) => c.name === "kitCreate")!.args as [string, number];
	const kit = JSON.parse(json) as Record<string, unknown>;
	expect(days).toBe(3);
	expect("keys" in kit).toBe(false);
	expect(kit.models).toEqual({ provider: "deepseek" });
	expect(kit.jarvis).toEqual({ directions: "Call me Sam." });
	expect(kit.routines).toEqual([{ bot: "Jarvis", name: "Morning brief", schedule: { kind: "cron", time: "07:30" }, time_zone: "Europe/London", instruction: "Brief me.", delivery: "assistant" }]);
	expect(kit.skills).toEqual([{ name: "ferry-check", description: "Ferry times", steps: "Ask the harbor." }]);
	expect(kit.home_area).toEqual({ name: "Home", latitude: 51.5, longitude: -0.12 });
	a.close();
});

test("on the Mac, Settings → Devices lists paired devices, unpairs one, and pairs a new one after both codes match", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, mcp: [], ssh: [], shell: null }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => ({}), "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Devices");
	await app.waitFor("Ready to pair");
	await app.waitFor("Old iPad");
	await app.waitFor("iPhone or iPad · Connected now");
	app.onDialog((dialog) => (dialog.title === 'Unpair "Old iPad"?' ? "Unpair" : null));
	await app.press("id:unpair-d1");
	await app.waitFor("Old iPad unpaired");
	expect(a.kitCalls.find((c) => c.name === "devicesUnpair")?.args[0]).toBe("d1");
	await app.press("id:pair-device");
	await app.waitFor("Waiting for the device…");
	a.deviceArrives();
	await app.waitFor("id:pair-code");
	await app.waitFor("314159");
	await app.waitFor('text:/It takes the place of "Old iPhone", the same device paired before/');
	await app.press("id:pair-commit");
	await app.waitFor("Ana's iPhone is paired");
	expect(a.kitCalls.some((c) => c.name === "pairAccept")).toBe(true);
	await app.waitFor("Ana's iPhone");
	a.close();
});

test("an iPhone connects to a Mac from the welcome screen, compares the six digits, and is paired once the Mac accepts", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], () => undefined);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:welcome-connect");
	await app.type("id:connect-code", "divergent://pair?relay=relay.example.com#c2VjcmV0");
	await app.press("id:connect-commit");
	await app.waitFor("id:connect-digits");
	await app.waitFor("271828");
	await app.waitFor("Paired with Studio");
	expect(a.kitCalls.find((c) => c.name === "connectStart")?.args[0]).toBe("divergent://pair?relay=relay.example.com#c2VjcmV0");
	a.close();
});

test("a paired device opens the Mac's bots: its Thread, a message and a signed Allow go to the hub, and an unreachable Mac turns the composer off", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const reach = { value: "connecting" as string };
	const hubSent: Record<string, unknown>[] = [];
	const hubSigned: { message: Record<string, unknown>; reason: string }[] = [];
	const hubView = {
		...state,
		bots: [{ id: "homelab", name: "Homelab", description: "", persona: "", handoffs: false, busy: false, folder: "Homelab" }],
		approvals: [{ id: "p9", key: "k-digest", botId: "homelab", tool: "ssh_exec", title: "Restart the server", detail: "ssh studio reboot", admin: false, canAlways: false, origin: "user", until: Date.now() + 60000, createdAt: Date.now() }],
	};
	const fromHub = (message: unknown) => a.push({ type: "hub-message", hubId: "h1", message });
	native["Agent.hubLinkStatus"] = () => ({ paired: true, hubName: "Studio", hubId: "h1", reach: reach.value, lastSeen: 1, joining: null });
	native["Agent.hubConnect"] = () => {
		if (reach.value === "connected") return;
		reach.value = "connected";
		fromHub(hubView);
		fromHub({ type: "thread", botId: "homelab", items: [{ kind: "answer", id: "h-a1", steps: [], text: "The server is up." }, { kind: "card", id: "h-c1", card: { type: "approval", approvalId: "p9" } }], hasEarlier: false });
	};
	native["Agent.hubSend"] = (message: string) => {
		const m = JSON.parse(message) as Record<string, unknown>;
		hubSent.push(m);
		if (m.requestId) fromHub({ type: "reply", client: "device:d1", requestId: m.requestId, ok: true, result: null });
	};
	native["Agent.hubConfirm"] = async (message: string, reason: string) => {
		hubSigned.push({ message: JSON.parse(message), reason });
		return true;
	};
	// The sidebar's list (an iPad in a wide window, here the desktop layout headless) has the Mac's bots too.
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.waitUntil(() => reach.value === "connected");
	await app.waitFor("On Studio");
	await app.press("id:hub-bot-homelab");
	await app.waitFor("The server is up.");
	await app.type("id:composer-input", "Check the disk");
	await app.press("id:send");
	await app.waitUntil(() => hubSent.some((m) => m.type === "bot-request" || m.type === "submit"));
	const submitted = hubSent.find((m) => (m.type === "bot-request" ? (m.command as { type: string }).type : m.type) === "submit")!;
	expect(JSON.stringify(submitted).includes("Check the disk")).toBe(true);
	// Nothing for the hub's bot went to this device's own agent.
	expect(a.sent.some((m) => m.includes("Check the disk"))).toBe(false);
	// The hub hears which of its Threads is on screen here, and that none is once this device's own bot shows.
	const toldHub = () => hubSent.filter((m) => m.type === "attend").at(-1);
	await app.waitUntil(() => toldHub()?.on === true && toldHub()?.botId === "homelab");
	await app.press("id:bot-jarvis");
	await app.waitUntil(() => toldHub()?.on === false && toldHub()?.botId === undefined);
	await app.press("id:hub-bot-homelab");
	await app.waitFor("The server is up.");
	// Allow on the hub's approval is signed through the approval key, naming the call's key.
	await app.press("id:approval-allow");
	await app.waitUntil(() => hubSigned.length > 0);
	const allow = hubSigned[0]!.message;
	const command = (allow.type === "bot-request" ? allow.command : allow) as Record<string, unknown>;
	expect(command.type).toBe("approval");
	expect(command.key).toBe("k-digest");
	expect(command.allow).toBe(true);
	expect(a.sent.some((m) => m.includes('"approval"'))).toBe(false);
	// The Mac goes away: the composer is off and says so. (The poll would reconnect; this Mac stays away.)
	native["Agent.hubConnect"] = () => undefined;
	reach.value = "unreachable";
	await app.waitFor("text:/Studio can't be reached/", { timeout: 8000 });
	// Its page is read-only: it is changed on the Mac, and neither the Mac nor this device is asked for its Directions.
	await app.press("id:about-bot");
	await app.waitFor("id:hub-bot");
	await app.waitFor("text:Homelab runs on Studio, which keeps its models, Directions, memory, usage and grants. Open Settings on Studio to see or change them.");
	await app.waitFor("id:bot-edit", { state: "gone" });
	await app.waitFor("id:primary-row", { state: "gone" });
	expect(hubSent.some((m) => ["memory", "directions"].includes(String(m.type === "bot-request" ? (m.command as { type: string }).type : m.type)))).toBe(false);
	expect(a.sent.some((m) => m.includes('"directions"') || m.includes('"type":"memory"') || m.includes("homelab"))).toBe(false);
	a.close();
});

test("two bots of the same name are told apart by where they run, in the list, on their Threads and on their places", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [{ kind: "answer", id: "a1", steps: [], text: "Hello from the iPhone." }], hasEarlier: false }], () => undefined);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const fromHub = (message: unknown) => a.push({ type: "hub-message", hubId: "h1", message });
	let connected = false;
	native["Agent.hubLinkStatus"] = () => ({ paired: true, hubName: "Studio", hubId: "h1", reach: connected ? "connected" : "connecting", joining: null });
	native["Agent.hubConnect"] = () => {
		if (connected) return;
		connected = true;
		fromHub({ ...state, tasks: [{ id: "t1", botId: "jarvis", role: "coder", tier: "fast", title: "Build the app", brief: "", status: "running", reports: [], createdAt: 1, updatedAt: 2 }] });
		fromHub({ type: "thread", botId: "jarvis", items: [{ kind: "answer", id: "h1", steps: [], text: "Hello from the Mac." }], hasEarlier: false });
	};
	native["Agent.hubSend"] = () => undefined;
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Hello from the iPhone.");
	// Its title says where this one runs once there is another device to tell it from.
	await app.waitFor("On This iPhone", { timeout: 10000 });
	await app.press("id:about-bot");
	await app.waitFor("id:place-tasks");
	expect(app.count("1 running")).toBe(0);
	await app.back();
	await app.back();
	await app.waitFor("On This iPhone");
	await app.waitFor("On Studio");
	await app.press("id:hub-bot-jarvis");
	await app.waitFor("Hello from the Mac.");
	expect(app.accessibility("id:about-bot")?.label).toBe("About Jarvis · On Studio");
	await app.press("id:about-bot");
	await app.waitFor("1 running");
	await app.press("id:place-tasks");
	await app.waitFor("Build the app");
	expect(app.accessibility("id:place-title")?.label).toBe("Tasks, Jarvis");
	a.close();
});

/** An iPhone whose window last showed the Mac's Jarvis, with a Jarvis of its own. */
const leftOnMac = (reach: () => string, hubState: Record<string, unknown> = {}) => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [{ kind: "answer", id: "a1", steps: [], text: "Hello from the iPhone." }], hasEarlier: false }], () => undefined);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const fromHub = (message: unknown) => a.push({ type: "hub-message", hubId: "h1", message });
	let sentAll = false;
	native["Agent.hubLinkStatus"] = () => ({ paired: true, hubName: "Studio", hubId: "h1", reach: reach(), lastSeen: Date.now() / 1000 - 7200, joining: null });
	native["Agent.hubConnect"] = () => {
		if (sentAll || reach() !== "connected") return;
		sentAll = true;
		fromHub({ ...state, ...hubState });
		fromHub({ type: "thread", botId: "jarvis", items: [{ kind: "answer", id: "h1", steps: [], text: "Hello from the Mac." }], hasEarlier: false });
	};
	native["Agent.hubSend"] = () => undefined;
	return { a, storage: { "last-bot": JSON.stringify({ id: "jarvis", name: "Jarvis", hub: "h1", mac: "Studio" }) } };
};

test("the app opens on the bot it was left on: this device's, or the Mac's by its name before the Mac answers", async () => {
	const lab = { ...state.bots[0]!, id: "homelab", name: "Homelab", folder: "Homelab" };
	const own = agent({ deepseek: true }, [{ type: "ready" }, { ...state, bots: [state.bots[0], lab] }, { type: "thread", botId: "homelab", items: [{ kind: "answer", id: "a1", steps: [], text: "Homelab here." }], hasEarlier: false }]);
	const first = await open("../App.tsx", { modules: own.modules, storage: { "last-bot": JSON.stringify({ id: "homelab", name: "Homelab", hub: null }) } });
	await first.waitFor("Homelab here.");
	own.close();

	const { a, storage } = leftOnMac(() => "connected");
	const app = await open("../App.tsx", { modules: a.modules, storage });
	await app.waitFor("Hello from the Mac.");
	expect(app.count("Hello from the iPhone.")).toBe(0);
	expect(app.accessibility("id:about-bot")?.label).toBe("About Jarvis · On Studio");
	a.close();
});

test("a Mac that is away when the app opens says so in its bot's Thread and places, and this device's bot is one tap away", async () => {
	const { a, storage } = leftOnMac(() => "unreachable");
	const app = await open("../App.tsx", { modules: a.modules, storage });
	await app.waitFor("id:mac-away");
	await app.waitFor("Jarvis runs there, and answers again once the Mac is awake and online.");
	await app.waitFor("Can't reach Studio");
	// Its page says so too, and offers no places that would look empty.
	await app.press("id:about-bot");
	await app.waitFor("id:bot-page >> id:mac-away");
	expect(app.count("id:bot-places")).toBe(0);
	await app.back();
	await app.back();
	await app.waitFor("text:/On Studio · can't be reached, last seen/");
	await app.press("id:hub-bot-jarvis");
	await app.press("Go to Jarvis on This iPhone");
	await app.waitFor("Hello from the iPhone.");
	await app.waitFor("On This iPhone");
	a.close();
});

test("a Mac that hasn't answered is in the list by its name, and Search says it was left out", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [{ kind: "answer", id: "a1", steps: [], text: "Hello from the iPhone." }], hasEarlier: false }], (m) => (m.type === "search" ? [{ entryId: 1, text: "Hello from the iPhone.", role: "assistant" }] : undefined));
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	native["Agent.hubLinkStatus"] = () => ({ paired: true, hubName: "Studio", hubId: "h1", reach: "unreachable", lastSeen: Date.now() / 1000 - 7200, joining: null });
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Hello from the iPhone.");
	await app.back();
	await app.waitFor("text:/On Studio · can't be reached, last seen/");
	await app.press("id:search-all");
	await app.type("label:Search all bots", "hello");
	await app.waitFor("id:result-jarvis-1");
	await app.waitFor("Not searched, because they couldn't be reached: Studio");
	a.close();
});

test("a bot of the Mac that waits on you is named on this device's Threads, though both are called Jarvis", async () => {
	const waiting = { approvals: [{ id: "p9", key: "k", botId: "jarvis", tool: "ssh_exec", title: "Restart the server", detail: "", admin: false, canAlways: false, origin: "user", until: Date.now() + 60_000, createdAt: Date.now() }] };
	const { a } = leftOnMac(() => "connected", waiting);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const status = native["Agent.hubLinkStatus"] as () => Record<string, unknown>;
	let dialed = false;
	native["Agent.hubLinkStatus"] = () => ({ ...status(), reach: dialed ? "connected" : "connecting" });
	const connect = native["Agent.hubConnect"] as () => void;
	native["Agent.hubConnect"] = () => {
		dialed = true;
		connect();
	};
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Hello from the iPhone.");
	await app.waitFor("Jarvis on Studio is waiting on you", { timeout: 10000 });
	await app.press("id:review-other-bot");
	await app.waitFor("Hello from the Mac.");
	expect(app.accessibility("id:about-bot")?.label).toBe("About Jarvis · On Studio");
	// On its own Thread the line is gone: the card is there.
	await app.waitFor("id:other-bot-waiting", { state: "gone" });
	a.close();
});

test("unpairing on a paired device takes effect at once, and says so when the Mac is told later", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => ({}));
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const paired = { value: true, told: false };
	native["Agent.hubLinkStatus"] = () => (paired.value ? { paired: true, hubName: "Studio", hubId: "h1", reach: "unreachable", lastSeen: 1, joining: null } : { paired: false, joining: null });
	native["Agent.hubConnect"] = () => undefined;
	native["Agent.hubUnpair"] = async () => {
		paired.value = false;
		return { told: paired.told };
	};
	const app = await open("../App.tsx", { modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-devices");
	await app.waitFor("id:hub-unpair");
	app.onDialog((dialog) => (dialog.title === "Unpair from Studio?" ? "Unpair" : null));
	await app.press("id:hub-unpair");
	await app.waitFor("text:Studio can't be reached now. It removes this device once it can be.");
	await app.waitFor("id:connect-mac");
	a.close();
});

test("a paired device without a model key of its own opens on the Mac's primary bot", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], () => undefined);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const connected = { value: false };
	const fromHub = (message: unknown) => a.push({ type: "hub-message", hubId: "h1", message });
	native["Agent.hubLinkStatus"] = () => ({ paired: true, hubName: "Studio", hubId: "h1", reach: connected.value ? "connected" : "connecting", joining: null });
	native["Agent.hubConnect"] = () => {
		if (connected.value) return;
		connected.value = true;
		fromHub({ ...state, primary: "homelab", bots: [state.bots[0], { ...state.bots[0], id: "homelab", name: "Homelab" }] });
		fromHub({ type: "thread", botId: "homelab", items: [{ kind: "answer", id: "h1", steps: [], text: "Hello from the Mac." }], hasEarlier: false });
	};
	native["Agent.hubSend"] = () => undefined;
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Hello from the Mac.", { timeout: 10000 });
	await app.waitFor("Set Up Jarvis", { state: "gone" });
	a.close();
});

test("Connect to a Mac scans the Mac's code: another code says so, and a pairing code goes on to the six digits", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], () => undefined);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:welcome-connect");
	await app.waitFor("id:connect-scanner");
	expect(app.nativeProps("id:connect-scanner")).toMatchObject({ name: "divergent.code-scanner", props: { label: "Camera, looking for the pairing code" } });
	await app.nativeEvent("id:connect-scanner", "state", { state: "scanning" });
	await app.nativeEvent("id:connect-scanner", "other", null);
	await app.waitFor("That code isn't a pairing code from a Mac.");
	expect(a.kitCalls.some((c) => c.name === "connectStart")).toBe(false);
	await app.nativeEvent("id:connect-scanner", "code", { text: "divergent://pair?relay=relay.example.com#c2VjcmV0" });
	// The camera is off from the moment a code is on its way.
	await app.waitFor("id:connect-scanner", { state: "gone" });
	await app.waitFor("271828");
	await app.waitFor("Paired with Studio");
	expect(a.kitCalls.filter((c) => c.name === "connectStart").map((c) => c.args[0])).toEqual(["divergent://pair?relay=relay.example.com#c2VjcmV0"]);
	a.close();
});

test("without the camera, Connect to a Mac says why and still takes a pasted link", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], () => undefined);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:welcome-connect");
	await app.nativeEvent("id:connect-scanner", "state", { state: "denied" });
	await app.waitFor("Divergent can't use the camera. Turn it on in Settings, or paste the link below.");
	await app.waitFor("id:scanner-settings");
	await app.type("id:connect-code", "divergent://pair?relay=relay.example.com#c2VjcmV0");
	await app.press("id:connect-commit");
	await app.waitFor("Paired with Studio");
	a.close();
});

test("a Mac that unpairs this device takes its bots away and says so; one that can't be reached can be paired again", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => ({}));
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const paired = { value: true };
	native["Agent.hubLinkStatus"] = () => (paired.value ? { paired: true, hubName: "Studio", hubId: "h1", reach: "unreachable", lastSeen: 1, joining: null } : { paired: false, joining: null });
	const app = await open("../App.tsx", { modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-devices");
	await app.press("id:connect-again");
	await app.waitFor("text:/This takes the place of pairing with Studio/");
	await app.waitFor("id:connect-scanner");
	await app.press("Cancel");
	await app.waitFor("id:connect-scanner", { state: "gone" });
	paired.value = false;
	a.push({ type: "hub-unpaired", hubName: "Studio" });
	await app.waitFor("Studio unpaired this device");
	await app.waitFor("id:connect-mac");
	a.close();
});
