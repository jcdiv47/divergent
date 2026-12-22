// Dates, times and durations as the app writes them.

export function clock(ms: number): string {
	return new Date(ms).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
}

export function dayAndTime(ms: number): string {
	const d = new Date(ms);
	const now = new Date();
	const sameDay = d.toDateString() === now.toDateString();
	const tomorrow = new Date(now.getTime() + 86_400_000).toDateString() === d.toDateString();
	const yesterday = new Date(now.getTime() - 86_400_000).toDateString() === d.toDateString();
	const time = clock(ms);
	if (sameDay) return `Today, ${time}`;
	if (tomorrow) return `Tomorrow, ${time}`;
	if (yesterday) return `Yesterday, ${time}`;
	return `${d.toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" })}, ${time}`;
}

export function ago(ms: number, now = Date.now()): string {
	const s = Math.max(0, Math.round((now - ms) / 1000));
	if (s < 45) return "Just now";
	const m = Math.round(s / 60);
	if (m < 60) return `${m} min ago`;
	const h = Math.round(m / 60);
	if (h < 24) return `${h} hr ago`;
	const d = Math.round(h / 24);
	return d === 1 ? "Yesterday" : `${d} days ago`;
}

export function elapsed(ms: number): string {
	const s = Math.max(0, Math.floor(ms / 1000));
	if (s < 60) return `${s}s`;
	const m = Math.floor(s / 60);
	return m < 60 ? `${m}m ${s % 60}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
}

export function shortDate(iso: string): string {
	const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
	const date = new Date(Date.UTC(y!, m! - 1, d!));
	return date.toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" });
}

export function bytes(n: number): string {
	if (n < 1024) return `${n} B`;
	if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
	return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

/** The start of a Markdown text as plain words on one line, for a preview. */
export function plainStart(markdown: string, length = 240): string {
	return markdown
		.slice(0, length * 4)
		.replace(/^\s*(```|~~~).*$/gm, "")
		.replace(/^\s*\|?[\s:|-]*-{3,}[\s:|-]*$/gm, "")
		.replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
		.replace(/^\s*(#{1,6}|>|[-*+]|\d+[.)])\s+/gm, "")
		.replace(/(\*\*|__|`)/g, "")
		.replace(/\*(\S[^*\n]*)\*/g, "$1")
		.replace(/^\s*\||\|\s*$/gm, "")
		.replace(/\s*\|\s*/g, " · ")
		.replace(/\s+/g, " ")
		.trim()
		.slice(0, length);
}
