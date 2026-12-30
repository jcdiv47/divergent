// The administrator's page (docs/architecture/administration.md "The administrator's page"). What may be done is decided
// by the manager: this shows it and asks. Names come from people, so they are only ever set as text.
"use strict";

const $ = (id) => document.getElementById(id);
const KEPT = "divergent-token";
let token = sessionStorage.getItem(KEPT);
let status = null;
let polling = 0;
/** Counts what was asked for, so that an older answer never replaces a newer one. */
let asked = 0;

function make(tag, text, className) {
	const made = document.createElement(tag);
	if (text) made.textContent = text;
	if (className) made.className = className;
	return made;
}

async function call(path, body) {
	const headers = token ? { Authorization: `Bearer ${token}` } : {};
	if (body) headers["Content-Type"] = "application/json";
	let response;
	try {
		response = await fetch(`api/${path}`, { method: body ? "POST" : "GET", headers, body: body && JSON.stringify(body) });
	} catch {
		throw new Error("The server doesn't answer.");
	}
	const said = await response.json().catch(() => ({}));
	if (response.status === 401) signOut();
	if (!response.ok) throw new Error(said.error ?? "That didn't work.");
	return said;
}

/** Asks for something that is answered with the new status, and shows that. */
async function update(path, body) {
	const mine = ++asked;
	const said = await call(path, body);
	if (mine === asked && token) show(said);
}

function signOut() {
	token = null;
	asked++;
	sessionStorage.removeItem(KEPT);
	clearTimeout(polling);
	for (const dialog of [$("ask"), $("connection"), $("key"), $("link")]) if (dialog.open) dialog.close();
	$("main").hidden = true;
	$("login").hidden = false;
	$("password").focus();
}

async function poll() {
	clearTimeout(polling);
	if (!token) return;
	try {
		if (!document.hidden) {
			await update("status");
			$("error").textContent = "";
		}
	} catch (error) {
		$("error").textContent = error.message;
	}
	if (token) polling = setTimeout(poll, $("link").open ? 1000 : 5000);
}

const day = (at) => new Date(at).toLocaleDateString(undefined, { dateStyle: "medium" });
const time = (at) => new Date(at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const count = (n, one, many) => `${n} ${n === 1 ? one : many}`;

function describe(person) {
	if (person.state === "erasing") return person.notErased ?? "Erasing…";
	if (person.state === "removed") return `Removed. Erased on ${day(person.erasedAt)}.`;
	if (person.state === "suspended") return "Suspended";
	if (!person.running) return "Starting, or not running";
	const { devices = 0, connected = 0, unlocked } = person.health ?? {};
	if (person.health?.joined === false) return "Hasn't joined yet";
	const parts = [unlocked ? "Unlocked" : "Locked", count(devices, "device", "devices"), `${connected} connected`];
	if (person.backup.error) parts.push(`backup failed: ${person.backup.error}`);
	else if (person.backup.at) parts.push(`backed up ${time(person.backup.at)}`);
	return parts.join(" · ");
}

function actions(person) {
	const { id, name, state } = person;
	const change = (what) => () => update("people/change", { id, do: what });
	const all = [];
	const joined = person.health?.joined !== false;
	if (state === "active" && person.running) {
		if (!joined) all.push(["Show Link", () => update("link", { id })]);
		else {
			all.push(["Reset Devices…", () => ask({
				title: `Reset the devices of ${name}?`,
				text: "For someone who lost every device. All their devices are signed out at once, and you get a link for a new one. It opens nothing without their recovery code.",
				go: "Reset Devices", danger: true, password: true,
				run: ({ password }) => update("link", { id, reset: true, password }),
			})]);
		}
	}
	if (state !== "erasing") {
		all.push(["Rename…", () => ask({ title: `Rename ${name}`, go: "Rename", name, run: (typed) => update("people/change", { id, do: "rename", name: typed.name }) })]);
	}
	if (person.administrator) return all;
	if (state === "active") {
		all.push(["Suspend…", () => ask({
			title: `Suspend ${name}?`,
			text: "Their bots stop, their space locks and their devices can't connect. Nothing is deleted. You can resume it at any time.",
			go: "Suspend", run: change("suspend"),
		})]);
	}
	if (state === "suspended") all.push(["Resume", change("resume")]);
	if (state === "active" || state === "suspended") {
		const text = state === "active" && person.health?.joined === false
			? "They haven't joined yet, so their empty space is deleted at once."
			: "Their bots stop and their devices can't connect. You can restore them for 30 days. After that, everything in their space is erased. Ask them to export first if they want to keep something.";
		all.push(["Remove…", () => ask({ title: `Remove ${name}?`, text, go: "Remove", danger: true, password: true, run: ({ password }) => update("people/change", { id, do: "remove", password }) }), true]);
	}
	if (state === "removed") all.push(["Restore", change("restore")]);
	if (state === "removed" || person.notErased) {
		all.push(["Erase Now…", () => ask({
			title: `Erase everything of ${name}?`,
			text: "Their conversations, notes and files on this server are deleted now. This can't be undone. Backups made before go after 35 days.",
			go: "Continue", danger: true,
			run: async () => ask({ title: `Really erase ${name}?`, text: "Enter your password to erase their space for good.", go: "Erase Now", danger: true, password: true, run: ({ password }) => update("people/change", { id, do: "erase", password }) }),
		}), true]);
	}
	return all;
}

function button([label, run, danger]) {
	const made = make("button", label, danger ? "danger" : "");
	made.addEventListener("click", async () => {
		made.disabled = true;
		try {
			await run();
			$("error").textContent = "";
		} catch (error) {
			$("error").textContent = error.message;
		}
		made.disabled = false;
	});
	return made;
}

const DID = { added: "Added", renamed: "Renamed", suspended: "Suspended", resumed: "Resumed", removed: "Removed", restored: "Restored", erase: "Began to erase", erased: "Erased", reset: "Reset the devices of", shared: "Shared", reshared: "Changed the connection", unshared: "Stopped sharing" };

function show(said) {
	const before = JSON.stringify([status?.people, status?.log, status?.connections]);
	status = said;
	$("login").hidden = true;
	$("main").hidden = false;
	$("server").textContent = said.name ?? "Divergent";
	const relay = said.relay.state === "ok" ? "Relay connected" : said.relay.state ? `Relay: ${said.relay.state}` : "Connecting to the relay…";
	const backup = !said.backup.on ? "backups are off" : said.backup.error ? `backup failed: ${said.backup.error}` : said.backup.at ? `backed up ${time(said.backup.at)}` : "not backed up yet";
	$("health").textContent = `${relay} · ${backup} · version ${said.version}`;
	// Only what changed, so that a button keeps its focus while the page looks again.
	if (before !== JSON.stringify([said.people, said.log, said.connections])) {
		$("people").replaceChildren(...said.people.map((person) => {
			const row = make("li");
			row.append(make("div", person.administrator && person.name !== "Administrator" ? `${person.name} (administrator)` : person.name, "name"), make("div", describe(person), "quiet"));
			const buttons = make("div", "", "buttons");
			buttons.append(...actions(person).map(button));
			row.append(buttons);
			return row;
		}));
		const shared = said.connections ?? [];
		$("connections").replaceChildren(...(shared.length ? shared.map(connectionRow) : [make("li", "Nothing is shared yet", "quiet")]));
		const log = [...(said.log ?? [])].reverse().slice(0, 50);
		$("log").replaceChildren(...(log.length ? log.map((entry) => {
			const row = make("li", `${DID[entry.what] ?? entry.what} ${entry.name ?? entry.id}`);
			row.append(make("div", time(entry.at), "quiet"));
			return row;
		}) : [make("li", "Nothing yet", "quiet")]));
	}
	showLink(said.link);
}

// ---- questions ------------------------------------------------------------------------------------------------------

let question = null;

function ask(wanted) {
	question = wanted;
	const box = $("ask");
	$("ask-title").textContent = wanted.title;
	$("ask-text").textContent = wanted.text ?? "";
	const [name, password] = [$("ask-name"), $("ask-password")];
	name.hidden = wanted.name === undefined;
	name.lastElementChild.required = !name.hidden;
	name.lastElementChild.value = wanted.name ?? "";
	password.hidden = !wanted.password;
	password.lastElementChild.required = !password.hidden;
	password.lastElementChild.value = "";
	box.querySelector(".error").textContent = "";
	$("ask-go").textContent = wanted.go;
	$("ask-go").className = wanted.danger ? "danger" : "primary";
	if (!box.open) box.showModal();
	(name.hidden ? password.hidden ? $("ask-cancel") : password.lastElementChild : name.lastElementChild).focus();
}

$("ask-cancel").addEventListener("click", () => $("ask").close());
$("ask").addEventListener("close", () => { $("ask-password").lastElementChild.value = ""; });
$("ask").querySelector("form").addEventListener("submit", async (event) => {
	event.preventDefault();
	const mine = question;
	$("ask-go").disabled = true;
	try {
		await mine.run({ name: $("ask-name").lastElementChild.value, password: $("ask-password").lastElementChild.value });
		// Unless it asked something else.
		if (question === mine) $("ask").close();
	} catch (error) {
		$("ask").querySelector(".error").textContent = error.message;
	}
	$("ask-go").disabled = false;
});

$("add").addEventListener("click", () => ask({
	title: "Add a person",
	text: "They get a space of their own with Jarvis in it. You get a link for their first device.",
	go: "Add", name: "", run: ({ name }) => update("people", { name }),
}));

// ---- connections ----------------------------------------------------------------------------------------------------

/** The connection that is edited: what is saved of it, its kind, and the key its host showed, with where that was. */
let edited = null;
const form = $("connection").querySelector("form");
const field = (name) => form.elements[name];
const destination = (one) => `${one.user}@${one.alias.includes(":") ? `[${one.alias}]` : one.alias}${one.port === 22 ? "" : `:${one.port}`}`;

function sharedWith(one) {
	if (!one.people) return "Everyone";
	const names = one.people.map((id) => status.people.find((person) => person.id === id)?.name).filter(Boolean);
	return names.length ? names.join(", ") : "Nobody";
}

function connectionRow(one) {
	const ssh = one.kind === "ssh";
	const row = make("li");
	row.append(make("div", one.name, "name"), make("div", ssh ? `SSH · ${destination(one)}${one.readOnly ? " · read only" : ""}` : `MCP · ${one.url}${one.hasToken ? " · token saved" : ""}`, "quiet"), make("div", `Shared with: ${sharedWith(one)}`, "quiet"));
	const buttons = make("div", "", "buttons");
	buttons.append(button(["Edit…", () => edit(one.kind, one)]));
	if (ssh) buttons.append(button(["Show Key", () => showKey(one)]));
	buttons.append(button(["Remove…", () => ask({
		title: `Stop sharing ${one.name}?`,
		text: `Nobody's bots can use it any more, and its ${ssh ? "key" : "token"} is deleted from this server.${ssh ? " Also remove the key's line from the host." : ""}`,
		go: "Remove", danger: true, password: true, run: ({ password }) => update("connections", { do: "remove", id: one.id, password }),
	}), true]));
	row.append(buttons);
	return row;
}

function showPeople() {
	$("connection-people").hidden = field("who").value !== "some";
}

const place = () => `${field("alias").value.trim().toLowerCase()} ${field("port").value || 22}`;

function showFingerprint() {
	const found = edited.found?.at === place() ? edited.found : null;
	$("connection-fingerprint").textContent = found ? found.fingerprint : "Not looked at yet";
	$("connection-look").textContent = found ? "Look Again" : "Look at the Host";
	return found;
}

function edit(kind, one) {
	form.reset();
	const ssh = kind === "ssh";
	edited = { kind, one };
	$("connection-title").textContent = one ? `Edit ${one.name}` : ssh ? "Share an SSH host" : "Share an MCP server";
	$("connection-mcp").hidden = ssh;
	$("connection-ssh").hidden = !ssh;
	for (const name of ["name", "url"]) field(name).required = !ssh;
	for (const name of ["alias", "user"]) field(name).required = ssh;
	for (const name of ["name", "url", "description", "alias", "user"]) field(name).value = one?.[name] ?? "";
	field("port").value = one?.port && one.port !== 22 ? one.port : "";
	field("readOnly").checked = one?.readOnly === true;
	field("token").placeholder = one?.hasToken ? "Saved. Enter a new one to replace it" : "If it needs one";
	$("connection-forget").hidden = !one?.hasToken;
	if (one && ssh) edited.found = { at: place(), hostKey: one.hostKey, fingerprint: one.fingerprint };
	showFingerprint();
	// Only for the administrator until they say otherwise.
	const chosen = one ? one.people : status.people.filter((person) => person.administrator).map((person) => person.id);
	field("who").value = chosen ? "some" : "all";
	$("connection-people").replaceChildren(...status.people.filter((person) => person.state !== "erasing").map((person) => {
		const label = make("label", "", "check");
		const box = make("input");
		box.type = "checkbox";
		box.value = person.id;
		box.checked = chosen?.includes(person.id) ?? false;
		label.append(box, person.name);
		return label;
	}));
	showPeople();
	form.querySelector(".error").textContent = "";
	$("connection").showModal();
	field(ssh ? "alias" : "name").focus();
}

async function lookAtHost() {
	const at = place();
	const error = form.querySelector(".error");
	error.textContent = "";
	if (!field("alias").value.trim()) {
		error.textContent = "Enter the host's address.";
		return;
	}
	const mine = edited;
	$("connection-look").disabled = true;
	$("connection-fingerprint").textContent = "Looking…";
	try {
		const found = await call("connections/look", { alias: field("alias").value.trim(), port: Number(field("port").value) || 22 });
		mine.found = { at, ...found };
	} catch (failed) {
		if (edited === mine) error.textContent = failed.message;
	}
	$("connection-look").disabled = false;
	if (edited === mine) showFingerprint();
}

form.addEventListener("submit", async (event) => {
	event.preventDefault();
	const { kind, one } = edited;
	const error = form.querySelector(".error");
	error.textContent = "";
	const body = { kind, id: one?.id, password: field("password").value, people: null };
	if (field("who").value === "some") {
		body.people = [...$("connection-people").querySelectorAll("input:checked")].map((box) => box.value);
		if (!body.people.length) {
			error.textContent = "Choose who gets this connection.";
			return;
		}
	}
	if (kind === "ssh") {
		const found = showFingerprint();
		if (!found) {
			await lookAtHost();
			if (!error.textContent) error.textContent = "Compare the fingerprint with the host's own, then save.";
			return;
		}
		Object.assign(body, { alias: field("alias").value, user: field("user").value, port: Number(field("port").value) || 22, hostKey: found.hostKey, readOnly: field("readOnly").checked });
	} else {
		Object.assign(body, { name: field("name").value, url: field("url").value, description: field("description").value, token: field("token").value, forgetToken: field("forgetToken").checked });
	}
	$("connection-go").disabled = true;
	try {
		const known = new Set((status.connections ?? []).map((each) => each.id));
		await update("connections", body);
		$("connection").close();
		const added = kind === "ssh" && !one && status?.connections?.find((each) => !known.has(each.id));
		if (added) showKey(added);
	} catch (failed) {
		error.textContent = failed.message;
	}
	$("connection-go").disabled = false;
});
for (const each of form.querySelectorAll("[name=who]")) each.addEventListener("change", showPeople);
for (const name of ["alias", "port"]) field(name).addEventListener("input", showFingerprint);
$("connection-look").addEventListener("click", lookAtHost);
$("connection-cancel").addEventListener("click", () => $("connection").close());
$("connection").addEventListener("close", () => { for (const name of ["password", "token"]) field(name).value = ""; });
$("add-mcp").addEventListener("click", () => edit("mcp"));
$("add-ssh").addEventListener("click", () => edit("ssh"));

function showKey(one) {
	$("key-title").textContent = `The key for ${one.name}`;
	$("key-text").textContent = `Add this line to ~/.ssh/authorized_keys of ${one.user} on the host. Until then nobody's bots can sign in. Removing it there ends the access.`;
	$("key-line").textContent = one.publicKey;
	$("key-copy").textContent = "Copy Key";
	$("key").showModal();
}
$("key-close").addEventListener("click", () => $("key").close());
$("key-copy").addEventListener("click", async () => {
	try {
		await navigator.clipboard.writeText($("key-line").textContent);
		$("key-copy").textContent = "Copied";
	} catch {
		getSelection().selectAllChildren($("key-line"));
	}
});

// ---- the link -------------------------------------------------------------------------------------------------------

function draw(rows) {
	const canvas = $("link-qr");
	const quiet = 4;
	const scale = 4;
	canvas.width = canvas.height = (rows.length + 2 * quiet) * scale;
	const paint = canvas.getContext("2d");
	paint.fillStyle = "#fff";
	paint.fillRect(0, 0, canvas.width, canvas.height);
	paint.fillStyle = "#000";
	rows.forEach((row, y) => [...row].forEach((square, x) => {
		if (square === "1") paint.fillRect((x + quiet) * scale, (y + quiet) * scale, scale, scale);
	}));
}

function showLink(link) {
	const box = $("link");
	if (!link) {
		if (box.open) box.close();
		return;
	}
	const name = status.people.find((person) => person.id === link.id)?.name ?? "";
	const ready = link.state === "ready";
	$("link-title").textContent = link.reset ? `New device for ${name}` : `First device for ${name}`;
	$("link-text").textContent = {
		waiting: "Making the link…",
		ready: `In Divergent, choose “I Have Divergent on Another Device”, then scan this or paste the link. It is good for ten minutes and one device. Whoever has it can use it, so send it privately.${link.reset ? " It asks for the recovery code." : ""} Keep this open until they are connected.`,
		joined: `Connected: ${link.name ?? "a device"}`,
		failed: link.error,
	}[link.state];
	$("link-qr").hidden = !ready || !link.qr;
	$("link-address").hidden = $("link-copy").hidden = !ready;
	if (ready && $("link-address").value !== link.link) {
		$("link-address").value = link.link;
		if (link.qr) draw(link.qr);
	}
	if (!ready) $("link-address").value = "";
	$("link-close").textContent = link.state === "joined" || link.state === "failed" ? "Done" : "Cancel Link";
	if (!box.open) {
		$("link-copy").textContent = "Copy Link";
		box.showModal();
		poll();
	}
}

async function endLink() {
	try {
		await update("link/end", {});
	} catch (error) {
		$("link-text").textContent = error.message;
	}
}

$("link-close").addEventListener("click", endLink);
$("link").addEventListener("cancel", (event) => {
	event.preventDefault();
	endLink();
});
$("link-copy").addEventListener("click", async () => {
	try {
		await navigator.clipboard.writeText($("link-address").value);
		$("link-copy").textContent = "Copied";
	} catch {
		$("link-address").select();
	}
});

// ---- signing in -----------------------------------------------------------------------------------------------------

$("login").addEventListener("submit", async (event) => {
	event.preventDefault();
	const error = $("login").querySelector(".error");
	const go = $("login").querySelector("button");
	error.textContent = "";
	go.disabled = true;
	try {
		({ token } = await call("login", { password: $("password").value }));
		sessionStorage.setItem(KEPT, token);
		$("password").value = "";
		await poll();
	} catch (failed) {
		error.textContent = failed.message;
	}
	go.disabled = false;
});
$("logout").addEventListener("click", async () => {
	await call("logout", {}).catch(() => {});
	signOut();
});
document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });

if (token) poll();
else signOut();
