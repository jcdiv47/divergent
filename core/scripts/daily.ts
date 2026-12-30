// Releases every app from this Mac soon after main changed them, with one version and build: the iPhone and iPad app to
// TestFlight, the Mac and Android apps to installed ones, which download the release by themselves
// (docs/architecture/platforms.md "Updates"). Nothing here closes the one in use.
//
//   bun run daily on       looks at main every minute
//   bun run daily off      no more; the copy of the repository stays
//   bun run daily now      starts a run at once, and tries again what failed
//   bun run daily status   whether it is on, and how the last runs ended
//
// A launch agent runs it in a copy of the repository of its own, so unfinished work here never ships and nothing here is
// disturbed. A run takes GitHub's main and stops when the apps are the ones released last. Before release.ts builds, signs
// and publishes, it runs every test that needs this Mac or the app: a pull request may be merged before GitHub had a Mac for
// its own. It commits nothing. The keys stay on this Mac (DEVELOPMENT.md "Release").

import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, join } from "node:path";

const LABEL = "dev.divergent.release";
const LOG = join(homedir(), "Library/Logs/Divergent Release.log");
const COPY = join(homedir(), ".local/share/divergent-release");
const PLIST = join(homedir(), `Library/LaunchAgents/${LABEL}.plist`);
const WHEN = "within a minute of a push to main";
const DOMAIN = `gui/${process.getuid!()}`;
const MINUTE = 60_000;

function stop(message: string): never {
	console.error(`daily: ${message}`);
	process.exit(1);
}

/** A command's output, or null when it fails. */
function read(...command: string[]): string | null {
	const { exitCode, stdout } = Bun.spawnSync(command, { stdin: "ignore", stderr: "ignore" });
	return exitCode === 0 ? stdout.toString().trim() : null;
}

const now = () => new Date().toISOString();

// What the runs remember, as refs in the copy: the commit they last finished with, released or not, and the one last
// released everywhere.
const TRIED = "refs/daily/tried";
const RELEASED = "refs/daily/released";
const commitAt = (ref: string) => read("git", "-C", COPY, "rev-parse", "--verify", "--quiet", ref);
function remember(ref: string, commit: string) {
	if (read("git", "-C", COPY, "update-ref", ref, commit) === null) stop(`Couldn't write ${ref} in ${COPY}.`);
}

type Step = { command: string[]; name?: string; cwd?: string; minutes?: number; env?: Record<string, string> };

/** Runs steps side by side in the copy, and returns what they said. When one fails, the rest still finish, and the run ends
 * there. A step that hangs, on a Keychain question nobody sees say, is stopped. */
async function steps(commit: string, ...all: Step[]): Promise<string> {
	const ended = await Promise.all(
		all.map(async ({ command, name = command.slice(0, 4).join(" "), cwd = COPY, minutes = 10, env = {} }) => {
			const began = Date.now();
			// One by itself says what it does as it goes; of several, each one's output comes in one piece.
			const alone = all.length === 1;
			if (alone) console.log(`\n$ ${name}`);
			const child = Bun.spawn(command, { cwd, env: { ...process.env, ...env }, stdin: "ignore", stdout: "pipe", stderr: alone ? "inherit" : "pipe", timeout: minutes * MINUTE, killSignal: "SIGKILL" });
			const [out, err] = await Promise.all([new Response(child.stdout).text(), child.stderr ? new Response(child.stderr).text() : "", child.exited]);
			console.log(`${alone ? "" : `\n$ ${name}\n`}${out}${err}(${name}: ${Math.round((Date.now() - began) / 1000)}s)`);
			const why = child.exitCode === 0 ? null : `${name} ${child.signalCode === "SIGKILL" ? `took over ${minutes} minutes` : `failed (exit ${child.exitCode})`}`;
			return { out, why };
		}),
	);
	const why = ended.flatMap((e) => e.why ?? []).join("; ");
	if (why === "") return ended.map((e) => e.out).join("\n");
	read("osascript", "-e", `display notification ${JSON.stringify(`${why}. See ${basename(LOG)} in Console.`)} with title "Divergent wasn't released"`);
	console.log(`${now()} failed: ${why}`);
	// It waits for the next push, or for `now`. A commit whose run was cut off, by a restart say, is tried again.
	remember(TRIED, commit);
	process.exit(1);
}

// Each file in a process of its own, as in tests.yml; the first builds what they share.
const UI_TESTS = `nsh test test/locales.test.ts && git ls-files -z '*.test.ts' '*.test.tsx' ':!test/locales.test.ts' |
	xargs -0 -n1 -P6 sh -c 'out=$(nsh test "$0" 2>&1); code=$?; printf "%s\\n" "$out"; exit $code'`;

async function releaseAll() {
	// Every minute, so it says nothing while there is nothing new, and a Mac that is offline isn't a failure.
	if (read("git", "-C", COPY, "fetch", "origin", "main") === null) return console.log(`${now()} couldn't reach GitHub`);
	const head = commitAt("FETCH_HEAD") ?? stop("The fetch brought no commit.");
	if (head === commitAt(TRIED)) return;
	console.log(`\n${now()} started`);
	// Ignored files stay: they are the build's caches.
	await steps(head, { command: ["git", "reset", "--hard", head] });
	await steps(head, { command: ["git", "clean", "-fd"] });
	const core = join(COPY, "core");
	const released = commitAt(RELEASED);
	const release = ["bun", "run", "release", "--publish", "--if-changed", ...(released === null ? [] : [`--since=${released}`])];
	await steps(head, { command: ["bun", "install", "--frozen-lockfile"], cwd: core });
	if ((await steps(head, { command: [...release, "--dry-run"], name: "release --dry-run", cwd: core })).includes("Nothing to release")) {
		// Brings the site up to date when the last run couldn't.
		await steps(head, { command: release, name: "release", cwd: core });
	} else {
		await steps(
			head,
			{ command: ["sh", "-c", "bun run check && bun test"], name: "the core's tests", cwd: core },
			{ command: ["sh", "-c", UI_TESTS], name: "the UI's tests", minutes: 40 },
			{ command: ["cargo", "test", "--locked"], name: "the native module's tests", cwd: join(COPY, "ext/divergent-native"), minutes: 40 },
			{ command: ["cargo", "test", "--locked", "-p", "divergent-host"], name: "the host's tests", cwd: join(COPY, "server"), minutes: 40 },
		);
		// Linked across the cores, as in testflight.yml: a third of the time, for apps about 10 MB larger. Waiting for Apple
		// can take 90 minutes.
		await steps(head, { command: release, name: "release", cwd: core, minutes: 180, env: { CARGO_PROFILE_RUNNER_LTO: "thin", CARGO_PROFILE_RUNNER_CODEGEN_UNITS: "16" } });
	}
	remember(RELEASED, head);
	remember(TRIED, head);
	console.log(`${now()} finished`);
}

function on() {
	const tools = ["bun", "nsh", "cargo", "go", "gh", "git"].map((tool) => dirname(Bun.which(tool) ?? stop(`${tool} isn't installed.`)));
	const env: Record<string, string> = { PATH: [...new Set([...tools, "/usr/bin", "/bin", "/usr/sbin", "/sbin"])].join(":") };
	for (const name of ["NSH_APP_STORE_KEY_ID", "NSH_APP_STORE_ISSUER_ID"]) env[name] = process.env[name] ?? stop(`Set ${name}.`);
	// The Android app's; release.ts says when one is missing.
	for (const name of ["ANDROID_HOME", "JAVA_HOME"]) if (process.env[name]) env[name] = process.env[name];
	if (read("gh", "auth", "status") === null) stop("Sign in to GitHub first: gh auth login");
	if (!existsSync(COPY)) {
		const origin = read("git", "-C", import.meta.dir, "remote", "get-url", "origin") ?? stop("This repository has no origin.");
		mkdirSync(dirname(COPY), { recursive: true });
		if (read("git", "clone", origin, COPY) === null) stop(`Couldn't clone ${origin}.`);
	}
	// An older script there releases the apps apart.
	if (read("git", "-C", COPY, "fetch", "origin", "main") === null) stop("Couldn't fetch GitHub's main.");
	if (!read("git", "-C", COPY, "show", "FETCH_HEAD:core/scripts/daily.ts")?.includes("function releaseAll(")) stop("GitHub's main doesn't have this script yet: push it first.");
	// The copy starts with main's script. Later runs bring the next one themselves.
	if (read("git", "-C", COPY, "reset", "--hard", "FETCH_HEAD") === null) stop(`Couldn't bring ${COPY} up to date.`);
	const entry = join(COPY, "core/scripts/daily.ts");
	// caffeinate keeps the Mac awake until the run ends. Interactive, since macOS delays a background job's timers, and
	// tests that wait on them run out of time.
	const string = (value: string) => `<string>${value.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</string>`;
	mkdirSync(dirname(PLIST), { recursive: true });
	writeFileSync(
		PLIST,
		`<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>${string(LABEL)}
	<key>ProgramArguments</key><array>${["/usr/bin/caffeinate", "-i", process.execPath, entry, "run"].map(string).join("")}</array>
	<key>EnvironmentVariables</key><dict>${Object.entries(env).map(([k, v]) => `<key>${k}</key>${string(v)}`).join("")}</dict>
	<key>StartInterval</key><integer>60</integer>
	<key>RunAtLoad</key><true/>
	<key>ProcessType</key><string>Interactive</string>
	<key>StandardOutPath</key>${string(LOG)}
	<key>StandardErrorPath</key>${string(LOG)}
</dict>
</plist>
`,
		{ mode: 0o600 },
	);
	read("launchctl", "bootout", `${DOMAIN}/${LABEL}`);
	if (read("launchctl", "bootstrap", DOMAIN, PLIST) === null) stop("launchd didn't take the job.");
	console.log(`On, ${WHEN}. Log: ${LOG}`);
}

function off() {
	read("launchctl", "bootout", `${DOMAIN}/${LABEL}`);
	rmSync(PLIST, { force: true });
	console.log(`Off. The copy of the repository stays in ${COPY}.`);
}

function start() {
	if (read("launchctl", "print", `${DOMAIN}/${LABEL}`) === null) stop("It is off: bun run daily on");
	read("git", "-C", COPY, "update-ref", "-d", TRIED);
	if (read("launchctl", "kickstart", `${DOMAIN}/${LABEL}`) === null) stop("launchd didn't start it.");
	console.log(`Started. Log: ${LOG}`);
}

function status() {
	const job = read("launchctl", "print", `${DOMAIN}/${LABEL}`);
	console.log(job === null ? "Off" : /\bstate = running/.test(job) ? "On, and running now" : `On, ${WHEN}`);
	const lines = existsSync(LOG) ? readFileSync(LOG, "utf8").split("\n") : [];
	const last = lines.filter((l) => /^\d{4}-\d\d-\d\dT\S+ (started|finished|failed|couldn't)|^Nothing to release|^Released /.test(l)).slice(-3);
	console.log(last.length === 0 ? "  It hasn't run yet." : last.map((l) => `  ${l}`).join("\n"));
}

const [command, ...rest] = process.argv.slice(2);
const act = { on, off, now: start, status, run: releaseAll }[command ?? ""];
if (act === undefined || rest.length > 0) stop("Use on, off, now or status.");
await act();
