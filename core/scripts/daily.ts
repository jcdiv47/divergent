// Releases the Mac and Android apps once a day from this Mac, when main changed them. Installed apps download the release
// by themselves (docs/architecture/platforms.md "Updates"), and nothing here closes the one in use.
//
//   bun run daily on       every day at 05:00, or when this Mac next wakes
//   bun run daily off      no more; the copy of the repository stays
//   bun run daily now      starts a run at once
//   bun run daily status   whether it is on, and how the last run ended
//
// A launch agent runs it in a copy of the repository of its own, so unfinished work here never ships and nothing here is
// disturbed. Each run takes GitHub's main, stops when the app is the one published last, and runs every test before
// release.ts builds, signs and publishes. It commits nothing. The keys stay on this Mac (DEVELOPMENT.md "Release").

import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";

const LABEL = "dev.divergent.release";
const PLIST = join(homedir(), `Library/LaunchAgents/${LABEL}.plist`);
const LOG = join(homedir(), "Library/Logs/Divergent Release.log");
const COPY = join(homedir(), ".local/share/divergent-release");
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

/** Runs one step in the copy. A step that hangs, on a Keychain question nobody sees say, is stopped. */
function step(command: string[], cwd = COPY, minutes = 10): string {
	console.log(`\n$ ${command.join(" ")}`);
	const { exitCode, stdout } = Bun.spawnSync(command, { cwd, stdin: "ignore", stdout: "pipe", stderr: "inherit", timeout: minutes * MINUTE, killSignal: "SIGKILL" });
	console.log(stdout.toString().trimEnd());
	if (exitCode === 0) return stdout.toString();
	const why = `${command.slice(0, 4).join(" ")} ${exitCode === null ? `took over ${minutes} minutes` : `failed (exit ${exitCode})`}`;
	read("osascript", "-e", `display notification ${JSON.stringify(`${why}. See Divergent Release.log in Console.`)} with title "Divergent wasn't released"`);
	console.log(`${new Date().toISOString()} failed: ${why}`);
	process.exit(1);
}

function run() {
	console.log(`\n${new Date().toISOString()} started`);
	step(["git", "fetch", "origin", "main"]);
	step(["git", "reset", "--hard", "FETCH_HEAD"]);
	// Ignored files stay: they are the build's caches.
	step(["git", "clean", "-fd"]);
	const core = join(COPY, "core");
	const release = ["bun", "run", "release", "mac", "--publish", "--if-changed"];
	step(["bun", "install", "--frozen-lockfile"], core);
	if (step([...release, "--dry-run"], core).includes("Nothing to release")) {
		// Brings the site up to date when the last run couldn't.
		step(release, core);
	} else {
		step(["bun", "run", "check"], core);
		step(["bun", "test"], core);
		step(["nsh", "test"], COPY, 40);
		step(release, core, 60);
	}
	console.log(`${new Date().toISOString()} finished`);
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
	const entry = join(COPY, "core/scripts/daily.ts");
	if (!existsSync(entry)) stop("GitHub's main doesn't have this script yet: push it first.");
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
	<key>StartCalendarInterval</key><dict><key>Hour</key><integer>5</integer><key>Minute</key><integer>0</integer></dict>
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
	console.log(`On: every day at 05:00, or when this Mac next wakes. Log: ${LOG}`);
}

function off() {
	read("launchctl", "bootout", `${DOMAIN}/${LABEL}`);
	rmSync(PLIST, { force: true });
	console.log(`Off. The copy of the repository stays in ${COPY}.`);
}

function status() {
	const job = read("launchctl", "print", `${DOMAIN}/${LABEL}`);
	console.log(job === null ? "Off" : /\bstate = running/.test(job) ? "On, and running now" : "On, every day at 05:00");
	const lines = existsSync(LOG) ? readFileSync(LOG, "utf8").split("\n") : [];
	const last = lines.filter((l) => /^\d{4}-\d\d-\d\dT\S+ (started|finished|failed)|^Nothing to release|^Released /.test(l)).slice(-3);
	console.log(last.length === 0 ? "It hasn't run yet." : last.join("\n"));
}

const command = process.argv[2];
if (command === "on") on();
else if (command === "off") off();
else if (command === "now") read("launchctl", "kickstart", `${DOMAIN}/${LABEL}`) === null ? stop("It's off: bun run daily on") : console.log(`Started. Log: ${LOG}`);
else if (command === "status") status();
else if (command === "run") run();
else stop("Use on, off, now or status.");
