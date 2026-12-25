// What the models read: the persona, one contract per role, and the built-in Board blueprints, bundled from agent/.

import persona from "../../../agent/persona.md";
import coder from "../../../agent/roles/coder.md";
import operator from "../../../agent/roles/operator.md";
import orchestrator from "../../../agent/roles/orchestrator.md";
import reader from "../../../agent/roles/reader.md";
import researcher from "../../../agent/roles/researcher.md";
import routine from "../../../agent/roles/routine.md";
import worker from "../../../agent/roles/worker.md";
import htmlPages from "../../../agent/skills/artifacts/html-pages.md";
import boardJson from "../../../agent/skills/artifacts/board/artifact.json";
import boardSkill from "../../../agent/skills/artifacts/board/SKILL.md";
import checklistJson from "../../../agent/skills/artifacts/checklist/artifact.json";
import checklistSkill from "../../../agent/skills/artifacts/checklist/SKILL.md";
import dashboardJson from "../../../agent/skills/artifacts/dashboard/artifact.json";
import dashboardSkill from "../../../agent/skills/artifacts/dashboard/SKILL.md";
import logJson from "../../../agent/skills/artifacts/log/artifact.json";
import logSkill from "../../../agent/skills/artifacts/log/SKILL.md";
import timelineJson from "../../../agent/skills/artifacts/timeline/artifact.json";
import timelineSkill from "../../../agent/skills/artifacts/timeline/SKILL.md";
import trackerJson from "../../../agent/skills/artifacts/tracker/artifact.json";
import trackerSkill from "../../../agent/skills/artifacts/tracker/SKILL.md";

export const PERSONA = persona;

export const ROLE_PROMPTS: Record<string, string> = { orchestrator, worker, researcher, operator, coder, reader, routine };

export type Blueprint = {
	name: string;
	description: string;
	skill: string;
	definition: {
		title: string;
		icon?: string;
		schema: unknown;
		data: unknown;
		logic?: string;
		views: { card: unknown; page?: unknown; widget?: unknown; components?: Record<string, unknown> };
	};
};

function blueprint(skill: string, definition: unknown): Blueprint {
	const name = /^name:\s*(.+)$/m.exec(skill)?.[1]?.trim() ?? "artifact";
	const description = /^description:\s*(.+)$/m.exec(skill)?.[1]?.trim() ?? "";
	const body = skill.replace(/^---[\s\S]*?---\s*/, "").trim();
	return { name, description, skill: body, definition: definition as Blueprint["definition"] };
}

export const BLUEPRINTS: Blueprint[] = [
	blueprint(checklistSkill, checklistJson),
	blueprint(trackerSkill, trackerJson),
	blueprint(logSkill, logJson),
	blueprint(timelineSkill, timelineJson),
	blueprint(boardSkill, boardJson),
	blueprint(dashboardSkill, dashboardJson),
];

/** How to build an HTML page, for the role that builds them. */
export const HTML_PAGES = htmlPages.trim();

/** A bot's persona under its name, with what the user added to it. */
export function personaText(name: string, extra: string): string {
	const text = PERSONA.replaceAll("{{name}}", name).trim();
	return extra.trim() ? `${text}\n\n${extra.trim()}` : text;
}

/** What a worker reads of the Persona. It follows the rules in it, but doesn't speak as the bot. */
export function workerPersona(persona: string): string | undefined {
	if (!persona.trim()) return undefined;
	return `What the user wrote for the assistant you work for. Follow any rules and preferences in it; how it says to speak is for the assistant's own messages, not your report:\n<persona>\n${persona.trim()}\n</persona>`;
}
