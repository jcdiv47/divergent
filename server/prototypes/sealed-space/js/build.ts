// Bundles probe.ts and storage.ts the way core/build.ts bundles the core. Usage: bun build.ts <out folder>
import { join } from "node:path";
const core = join(import.meta.dir, "../../../../core");
const esbuild = await import(join(core, "node_modules/esbuild/lib/main.js"));
for (const name of ["probe", "storage"]) await esbuild.build({
	entryPoints: [join(import.meta.dir, `${name}.ts`)], outfile: join(process.argv[2]!, `${name}.js`), nodePaths: [join(core, "node_modules")],
	bundle: true, format: "iife", platform: "browser", target: "es2022", keepNames: true, legalComments: "none", logLevel: "warning",
	loader: { ".md": "text" }, define: { "process.env.NODE_ENV": '"production"' }, tsconfig: join(core, "tsconfig.json"),
	plugins: [{ name: "stubs", setup(build: any) {
		build.onResolve({ filter: /^node:|^cross-spawn$/ }, (a: any) => ({ path: a.path, namespace: "stub" }));
		build.onLoad({ filter: /.*/, namespace: "stub" }, (a: any) => ({ contents: `throw new Error(${JSON.stringify(a.path)});`, loader: "js" }));
	} }],
});
