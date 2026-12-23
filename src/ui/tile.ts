// The colors that identify something (a Settings category, a bot) and never signal a state.

export const TILE_COLORS = ["blue", "indigo", "purple", "pink", "orange", "green", "cyan", "gray"] as const;
export type TileColor = (typeof TILE_COLORS)[number];

export const tileBg: Record<TileColor, string> = {
	blue: "bg-tile-blue",
	orange: "bg-tile-orange",
	pink: "bg-tile-pink",
	green: "bg-tile-green",
	indigo: "bg-tile-indigo",
	gray: "bg-tile-gray",
	cyan: "bg-tile-cyan",
	purple: "bg-tile-purple",
};
