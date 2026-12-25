// The app's theme as an HTML page gets it (docs/architecture/artifacts.md "HTML pages").

import { colorScheme, token } from "nsh";

/** The theme tokens a page can use, as CSS variables of the same names. */
const TOKENS = ["background", "foreground", "card", "card-foreground", "muted", "muted-foreground", "primary", "primary-foreground", "border", "success", "warning", "destructive", "chart-1", "chart-2", "chart-3", "chart-4", "chart-5"] as const;

export const pageTheme = () => `:root{color-scheme:${colorScheme()};--radius:12px;${TOKENS.map((name) => `--${name}:${token(name)}`).join(";")}}`;
