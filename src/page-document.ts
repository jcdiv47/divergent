// The document an artifact's HTML page runs in (docs/architecture/artifacts.md "HTML pages"): an outer page the app
// writes, which holds the bot's page in a sandboxed frame with an opaque origin and no network. What the page asks for
// comes out as text, which the app checks.

export type PageState = { model: Record<string, unknown>; theme: string; readOnly: boolean };

/** Everything not named is blocked, so nothing is fetched, submitted or navigated to; the frame inherits it. */
const POLICY = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:; form-action 'none'; base-uri 'none'; webrtc 'block'";

/** JSON that can stand in a script: nothing in it ends the script or starts a comment. */
const literal = (value: unknown) => JSON.stringify(value).replace(/</g, "\\u003c").replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");

/** Runs in the frame before the page: `window.nsh`, and the app's theme as CSS variables. */
const INNER = String.raw`(() => {
  let state = __STATE__;
  const subscribers = new Set();
  const app = window.parent;
  const nsh = {
    get model() { return state.model; },
    get readOnly() { return state.readOnly; },
    postMessage(message) { app.postMessage({ nsh: "propose", data: typeof message === "string" ? message : JSON.stringify(message) }, "*"); },
    subscribe(render) { subscribers.add(render); render(state.model); return () => subscribers.delete(render); },
  };
  try { Object.defineProperty(window, "nsh", { value: nsh, configurable: true }); } catch { window.nsh = nsh; }
  for (const name of ["RTCPeerConnection", "webkitRTCPeerConnection"]) try { Object.defineProperty(window, name, { value: undefined }); } catch {}
  window.addEventListener("message", (event) => {
    if (event.source !== app || !event.data || event.data.nsh !== "state") return;
    event.stopImmediatePropagation();
    const changed = JSON.stringify(event.data.state.model) !== JSON.stringify(state.model);
    state = event.data.state;
    document.getElementById("nsh-theme").textContent = state.theme;
    if (!changed) return;
    if (subscribers.size === 0) app.postMessage({ nsh: "reload" }, "*");
    else for (const render of subscribers) render(state.model);
  });
})()`;

/** Runs in the outer page: makes the frame, and passes texts between it and the app. */
const OUTER = String.raw`(() => {
  const page = __PAGE__, inner = __INNER__;
  let state = __STATE__;
  const post = (text) => window.nsh.postMessage(text);
  const literal = (value) => JSON.stringify(value).replace(/</g, "\\u003c").replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
  const frame = document.createElement("iframe");
  frame.setAttribute("sandbox", "allow-scripts allow-forms");
  frame.title = document.title;
  const load = () => {
    frame.srcdoc = '<!doctype html><meta charset="utf-8"><style id="nsh-theme">' + state.theme + '</style><style>' +
      'body{margin:0;padding:16px;background:var(--background);color:var(--foreground);font:16px/1.5 -apple-system,system-ui,sans-serif}*{box-sizing:border-box}' +
      '</style><script>' + inner.replace("__STATE__", () => literal(state)) + '</' + 'script>' + page;
  };
  window.addEventListener("message", (event) => {
    if (event.source === frame.contentWindow && event.source !== null) {
      const message = event.data;
      if (message && message.nsh === "propose") post(String(message.data));
      else if (message && message.nsh === "reload") load();
      return;
    }
    if (event.source && event.source !== window) return;
    try { state = JSON.parse(event.data); } catch { return; }
    document.getElementById("theme").textContent = state.theme;
    if (frame.contentWindow) frame.contentWindow.postMessage({ nsh: "state", state }, "*");
  });
  load();
  document.body.append(frame);
})()`;

const escaped = (text: string) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;");

export function pageDocument(title: string, html: string, state: PageState): string {
	const page = html.replace(/^\s*<!doctype[^>]*>/i, "");
	const values: Record<string, unknown> = { __PAGE__: page, __INNER__: INNER, __STATE__: state };
	const script = OUTER.replace(/__PAGE__|__INNER__|__STATE__(?="?;)/g, (name) => literal(values[name]));
	return `<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="${POLICY}"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${escaped(title)}</title><style id="theme">${state.theme}</style><style>html,body{margin:0;height:100%;overflow:hidden;background:var(--background)}iframe{display:block;border:0;width:100%;height:100%}</style></head><body><script>${script}</script></body></html>`;
}

/** The most a page may send at once, in characters. */
const PROPOSAL_LIMIT = 8192;

export type Proposal = { action: string; args: Record<string, unknown> };

/** What the page asks for, when it reads as an action with its arguments. */
export function readProposal(data: string): Proposal | null {
	if (data.length > PROPOSAL_LIMIT) return null;
	try {
		const { action, args = {} } = JSON.parse(data) as { action?: unknown; args?: unknown };
		if (typeof action !== "string" || action === "" || typeof args !== "object" || args === null || Array.isArray(args)) return null;
		return { action, args: args as Record<string, unknown> };
	} catch {
		return null;
	}
}
