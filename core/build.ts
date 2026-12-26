// Bundles the agent core for divergent-host's QuickJS VM:
//   src/main.ts → ../server/divergent-host/assets/agent.js   (build.rs compiles it to the bytecode the host embeds)
// The prompts in ../agent/ are bundled as text, the blueprints as JSON.
// Usage: bun build.ts [--watch]

import { mkdirSync, statSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import * as esbuild from "esbuild";

const root = join(import.meta.dir, "..");
const out = join(root, "server/divergent-host/assets/agent.js");

// pi-mcp's stdio transport (and its cross-spawn) and OAuth callback server need Node; the app has neither. Local
// programs run through the host's own process bindings instead.
const stubs: esbuild.Plugin = {
	name: "stubs",
	setup(build) {
		build.onResolve({ filter: /^node:|^cross-spawn$/ }, (args) => ({ path: args.path, namespace: "node-stub" }));
		build.onLoad({ filter: /.*/, namespace: "node-stub" }, (args) => ({
			contents: `throw new Error(${JSON.stringify(`${args.path} is not available in divergent-host`)});`,
			loader: "js",
		}));
	},
};

mkdirSync(dirname(out), { recursive: true });
const result = await esbuild.build({
	entryPoints: [join(import.meta.dir, process.env.ENTRY ?? "src/main.ts")],
	outfile: out,
	bundle: true,
	format: "iife",
	// The `browser` condition swaps the provider SDKs' Node internals for their fetch-only ones.
	platform: "browser",
	// QuickJS-ng runs ES2023; esbuild lowers anything newer.
	target: "es2022",
	// Bytecode has no use for minifying, which takes the names out of stacks.
	minify: false,
	keepNames: true,
	legalComments: "none",
	logLevel: "warning",
	loader: { ".md": "text" },
	define: { "process.env.NODE_ENV": '"production"' },
	plugins: [stubs],
	tsconfig: join(import.meta.dir, "tsconfig.json"),
	metafile: true,
});
const kb = (statSync(out).size / 1024).toFixed(0);
console.log(`${relative(root, out)}  ${kb} KB`);
if (result.errors.length > 0) process.exit(1);
