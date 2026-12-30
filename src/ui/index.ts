// What the app adds to nsh-ui, its component library: compositions of the library's components that the app repeats, and
// the few controls the library lacks. Features import the library's own components from "nsh-ui" and these from here, and
// never a control from `nsh/base` that the library has too.
// The theme's `font-sans`: the file holds every weight and names itself "Figtree Light", as the theme therefore does too.
import "../../assets/fonts/Figtree-Variable.woff2";
import "./words";

export { BotAvatar, BOT_SYMBOLS, type BotSymbol, type Face, type Look, LookPicker } from "./BotAvatar";
export { ChatHead, ChatRow } from "./ChatRow";
export { Chart, type ChartKind, type ChartSeries, type ChartValue, Ring } from "./charts";
export { CodeScanner } from "./CodeScanner";
export { CheckItem, DateField, Filters, NumberStepper, Picker, Segmented, type SegmentedOption, SettingSwitch, ValueSlider } from "./controls";
export { confirm, ContentSheet, FormSheet, TitledDialog } from "./dialogs";
export { Appear, Arrive, EmptyState, Reflow } from "./feedback";
export { InlineField, KeyField, type KeyFieldControl, Labelled, PageEditor, SearchField, TextArea, TextField } from "./fields";
export { glass, glassFill, liquidGlass } from "./glass";
export { Disclosure, Group, IconTile, KeyValue, Markdown, Metric, ProgressBar, Row, StatusDot } from "./grouped";
export { haptics } from "./haptics";
export { Icon, type IconName, type IconTone } from "./Icon";
export { IconButton } from "./IconButton";
export { type Action, ActionMenu, MenuItem, ObjectMenu, PlaceTitle, TitleButton } from "./menus";
export { distance, duration, ease, glideNextLayout, gliding, scale, spring, transition } from "./motion";
export { ResultRow } from "./ResultRow";
export { largeText, panelRadius, pointer } from "./size";
export { StandingContext } from "./standing";
export { continuous, focusRing, GlassBar, Pressable, ScrollEdge } from "./surfaces";
export { type Tick, TickRail, tickRailWidth } from "./TickRail";
export { TILE_COLORS, type TileColor } from "./tile";
export { AppToaster, toastError } from "./toasts";
