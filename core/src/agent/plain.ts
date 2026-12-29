/** The start of a Markdown text as plain words on one line, for a notification, which shows no Markdown. */
export function plainText(markdown: string, most = 400): string {
	const plain = markdown
		.slice(0, most * 4)
		.replace(/^[ \t]*(```|~~~).*$/gm, "")
		.replace(/^[ \t]*\|?[ \t]*:?-+:?[ \t]*(\|[ \t]*:?-+:?[ \t]*)+\|?[ \t]*$/gm, "")
		.replace(/^[ \t]*([-*_])([ \t]*\1){2,}[ \t]*$/gm, "")
		.replace(/!?\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)/g, "$1")
		.replace(/^([ \t]*>)+/gm, "")
		.replace(/^[ \t]*(#{1,6}|[-*+]|\d+[.)])[ \t]+/gm, "")
		.replace(/(?<![\w*])(\*{1,3}|_{1,3})(?=\S)(.+?)(?<=\S)\1(?![\w*])/g, "$2")
		.replace(/`/g, "")
		.replace(/\s+/g, " ")
		.trim();
	return plain.length > most ? `${plain.slice(0, most - 1).trimEnd()}…` : plain;
}
