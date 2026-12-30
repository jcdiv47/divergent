// Pointer or touch, and what follows from it. A library control sizes itself for the device; what is here is for what the
// app draws beside one.

import { fontScale, platform } from "nsh";

/** A pointer and a keyboard: macOS, Windows, Linux, desktop browsers. */
export const pointer = platform.desktop;

/** A phone's text so large (one and a half times the usual) that things side by side go one under the other. */
export const largeText = () => !pointer && fontScale() >= 1.5;

/** The corners of a surface between a control and a card (a bubble, the composer, a card of the Thread): the composer's
 * round buttons, 4 points in, stay concentric with them. */
export const panelRadius = pointer ? "rounded-(--panel-radius)" : "rounded-(--panel-radius-touch)";
