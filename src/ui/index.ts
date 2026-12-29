// The app's styled components. Features import from here, never from `nsh/base`.
export { BotAvatar, BOT_SYMBOLS, type BotSymbol, type Face, type Look, LookPicker } from "./BotAvatar";
export { Button, ButtonRow, IconButton, type ButtonVariant } from "./Button";
export { ChatHead, ChatRow } from "./ChatRow";
export { ResultRow } from "./ResultRow";
export { Chart, type ChartKind, type ChartSeries, type ChartValue, Ring } from "./charts";
export { Select, Switch, type SelectOption } from "./controls";
export { confirm, ContentSheet, Dialog, FormSheet, PageSheet } from "./Dialog";
export { StandingContext } from "./standing";
export { Appear, Arrive, Banner, Empty, Reflow, Skeleton, Spinner } from "./feedback";
export { CodeScanner } from "./CodeScanner";
export { Field, KeyField, type KeyFieldControl, SearchField, SearchTrigger, TextArea } from "./Field";
export { Icon, type IconName, type IconTone } from "./Icon";
export { ContextMenu, Menu, MenuItem, MenuLabel, MenuSeparator, PlaceTitle, Popover, popupSurface, SystemMenu, TitleButton } from "./Menu";
export {
  distance,
  duration,
  ease,
  glideNextLayout,
  gliding,
  popupMotion,
  popupStartingFor,
  type PopupPlacement,
  scale,
  spring,
  tooltipMotion,
  transition,
  waveDelay,
} from "./motion";
export { haptics } from "./haptics";
export { Segmented, type SegmentedOption } from "./Segmented";
export { dimensions, largeText, pointer, type Size } from "./size";
export { Avatar, Badge, type BadgeTone, Card, Chip, Filters, GlassBar, GlassPanel, ListRow, Pill, Pressable, ReactionChip, ReactionOption, ScopeButton, ScrollEdge, SectionHeader, Separator } from "./surfaces";
export { glass, glassDestructiveFill, glassFill, glassProminentFill, type GlassKind, type GlassTint, liquidGlass } from "./glass";
export { type Action, ActionMenu, DateField, ObjectMenu, Slider, Stepper } from "./inputs";
export { type Tick, TickRail, tickRailWidth } from "./TickRail";
export { toast, toastError, Toaster } from "./Toast";
export { hint } from "./Tooltip";
export { Checkbox, Disclosure, Group, IconTile, InlineField, KeyValue, Markdown, Metric, Progress, Row, StatusDot } from "./grouped";
export { TILE_COLORS, type TileColor } from "./tile";
