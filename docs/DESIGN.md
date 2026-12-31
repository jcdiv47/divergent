# Divergent app: design standards

A person's bots are equal, and each has a private Thread. Rooms show what members say
to the group. Keep [answers](architecture/orchestration.md#narration-and-answers)
visible, with supporting details available on demand. Review each request in the Thread where it started.

## Targets

Every device (Mac, iPhone, iPad, Android) shows the same bots, which live in the person's space on the server
([Server](architecture/server.md)). A device draws from its own copy at once and says when that copy isn't current.

- **Android**: the iPhone's layout in the same TSX, with Material system controls where NSH maps them and the system's
  Back. A wider layout for tablets is Later.

- **Minimum OS: iOS 26, iPadOS 26, macOS 26.** Liquid Glass is on every target, so nothing needs a fallback material.
- **Mobile first: iOS**. System headers and back, 44pt touch targets, body text 16pt, safe areas,
  the keyboard following the composer.
- **iPad**: a compact window uses the iPhone layout.
  A window of at least 760 × 540pt in the regular horizontal size class uses the sidebar layout of the Mac. The
  device is named This iPad whatever the window size.
- **macOS**: a sidebar workspace: the title bar is hidden, a
  sidebar on its own ground with a hairline beside it (the traffic lights at its top) holds [Search](#search), the [list of bots](#the-list-of-bots), then the places of the one shown
  (Board, Tasks, Routines, Notes, Library) under its avatar and name with its pinned pages, and Settings at the bottom left, its icon alone (named for screen readers, and in a tooltip with a pointer); the stack shows beside it. The Thread reads in a centred column of at most 768pt, and
  the [details of its bot](#managing-bots) open beside it.
  The menu bar has Settings… (⌘,), a Go menu (⌘1–⌘6, ⌘F, and ⌥⌘↑ ⌥⌘↓ through your messages) and a Bot menu (the bots in the order they were made, ⌃1–⌃9, so a
  shortcut stays with its bot while the list moves; the rooms; New Bot… and New Room…).
  Menu items that open a place or a window carry its SF Symbol. A mouse's back button leaves a page, as Back does.
  Keep the current Thread selection local to each window.
  Settings is its own window (⌘, or the sidebar's Settings), never a place in the main one's stack.
  A dialog opens in the window it was asked for in, never behind it, and closes with that window.
- Web and TUI: not targets.

## Reach

How deep an action sits follows how often it is done. From the Thread:

- **One tap** (one click or one key on the Mac): send, stop, dictate, Talk, attach, Allow or Deny the approval in this
  Thread, answer a decision, Copy or Read Aloud an answer, open a citation, Try Again, Jump to Latest. On the Mac
  and a wide iPad, Search and every place in the sidebar too, and on the Mac a shortcut for each place (⌘1–⌘6, ⌘F, ⌘,) and each bot
  (⌃1–⌃9), and any of your loaded messages through the [message rail](#message-rail) or ⌥⌘↑ and ⌥⌘↓.
- **Two taps**: on a phone another bot or a room (Back to [the list](#the-list-of-bots), then its row), a place of the bot
  (the Thread's title, then the place on [the bot's page](#managing-bots)), Settings (Back, then the gear at the foot) and [Search](#search)
  (Back, then the magnifying glass); on the Mac and a wide iPad the same place of another bot, through [the title](#whose-page-it-is); the approval
  another bot waits on (**Review** above the composer, then Allow or Deny); a photo or a document from the attach menu.
- **Three taps**: a control on a pinned page (check an item), on its tile on the Board; opening a page, a note or a link from
  the [Library](#the-library).
- Deeper: setting things up and changing them (Settings categories and their pages), history, archives.

A frequent action never hides behind a page whose only job is choosing (a list pushed to pick one name is a menu): the list
of bots also says what each has said and what waits, and a bot's page what its places hold. A
rare action never takes a frequent one's place. Any change to where something lives keeps this table true.

## Visual language

- **One theme file** decides the look: the tokens of the [component library](#the-ui-layer) and, beside them, the few the app
  draws with itself, each derived from the library's. A change of theme is a change of that file.
- `fill` is a translucent wash of the foreground (7%, 10% in dark) for tracks, tiles and quoted text, so they show on the
  page and on cards alike. `hover`, `pressed` and `selection` are washes of the same ink.
- Content first on quiet, green-tinted neutrals: white (near black in dark) under everything, `card` for what stands on it,
  one accent for the principal action and the user's own messages (`primary`, `bubble`): `#0071E3` in light and dark, with
  white text on it. Controls that only hold a state (a check, a slider's range) are in ink, not in the accent. The accent as
  text, a link or an icon is `link`, which reads on the page in both: `#0066CC` light, `#2997FF` dark. Status colors only for
  their meaning, on a state's icon and its badge alike: `destructive` (errors, a failed task), `warning` (`warning-surface`)
  for what waits on you or is blocked, `success` for what is done, allowed or connected, `info` (the accent) for what is
  running. Words on `warning-surface` take `warning-ink`. Widgets, the share sheet and the Live
  Activity use the system's own blue (`UIColor.systemBlue`).
- The typeface is **Figtree**, which the app carries, with the system's own for what it lacks (Chinese) and for code.
- One place names things by color: the Settings categories, as in the system's own Settings. Each category has a
  filled tile in an Apple system color (blue, orange, pink, green, indigo, gray, cyan, purple) with a white glyph,
  fixed per category so it can be found by color. These colors identify; they never signal state, and they appear
  nowhere else.
- Liquid Glass only for what floats over content: the Thread's header buttons (the system's glass bar items) and its
  title, the composer, Settings at the foot of the phone's list, Search's field and button over its results, and a phone's
  [formatting bar](#writing-a-note). Never glass on lists, settings rows or cards in the flow. Menus and lists that pop up are
  translucent over a blur (`menu`), which the theme sets.
- Surfaces: every page is on `background`, on phones too; `card` for the cards on it, without an edge or a shadow;
  `popover` for dialogs and what pops up; `sidebar` for the Mac's sidebars. The system header takes the page's ground,
  never the system's black or white: it is opaque on every page but the Thread.
- Scroll edges: what scrolls under the Thread's header and composer, a room's composer, a phone page's header, or the head and foot of the
  Mac's sidebar dissolves into the page's ground
  (`ScrollEdge`), so no control is read through text and nothing is cut at a line.
- Lists are inset grouped, as in iOS Settings: consecutive `Row`s go in one `Group`, never loose on the page. A
  card inside a `Group` becomes one more item of it (no card in a card). Destructive row actions sit apart
  at the trailing edge and confirm with `AlertDialog`.
- Radii from the theme: buttons, badges, filters and segmented controls are pills (`button-radius` and its like); fields
  `input-radius` (8pt); what pops up `popover-radius` (14pt); toasts and notices 16pt; groups, tiles of the Board, dialogs
  and sheets `card-radius` (28pt). The rest follows `radius` (10pt): `radius-sm` (6pt) icon tiles and chips in text,
  `radius-lg` (10pt) sidebar rows and blocks of code. Bubbles, the composer and the cards of the Thread take `panel-radius`
  (20pt, 26pt under a finger): the composer's round buttons plus its 4pt ring, so they stay concentric.
- Spacing on the Tailwind scale: 4 inside a control, 8 between related controls, 16 inside a card, 16 page inset,
  24 between sections.
- Type: `text-base` body (answers, messages), `text-sm` metadata and card bodies, `text-xs` badges,
  `text-lg font-semibold` page titles on phones. The Mac is denser, as System Settings: `text-base font-semibold`
  titles, `text-sm` row titles and section titles (in the foreground color), `text-xs` row details and group notes.
- Copy: titles, buttons, menu items, section and category titles, segment labels and alert actions take title case,
  as Apple writes them (Start Jarvis, Save Key, Look and Language, Always Allowed): every word capitalized except
  articles, coordinating conjunctions and short prepositions, unless first or last ("Set Up", "Turn On" keep their
  particle). Sentences take sentence case: descriptions, notes, errors, status badges and labels ("Asks first",
  "Needs a model key"), input field labels and checklist statements.
  A section title never repeats its page's title, and phones show section titles as iOS 26 does, never in capitals.
  Title case and sentence case are English's; Chinese copy follows [Language](#language).
- Mac rows (`Row` with `action`): an icon alone in a narrow lane (muted, or a state's color: a saved key's check), the
  title and its detail, and one small pill button in a fixed trailing lane (Add…, Remove…, Open…), as System Settings.
  An ellipsis means the button asks or opens something more.
- Let status messages wrap beside the dot at accessibility sizes. Keep the full message
  in the card even when the Thread header uses a compact label.
- At the largest accessibility text size every screen still works: the welcome screen scrolls to the key field,
  **Start Jarvis** and **Open Settings**; labels and icons fit their controls; the notices at the top of Settings wrap;
  with the software keyboard up, Send stays above the input; expanded answer steps fit above the composer; during a
  live answer Stop and Send stay separate, and stopping leaves the draft editable. On phones, from one and a half times the usual text size, a row's
  `value` goes under its words, which keep the row's width.
- Where the system draws no glass, the Thread's title keeps its edge without a shadow: a system header cuts off what falls outside it.
- Toasts show in the window you are in. They go when you turn to another window, so an old one never covers its controls;
  while the app is behind others they wait.
- The mark is **Orbits**: two loops of growing size that leave from one point at the lower left and come back to it, around
  a core, as work goes out from one conversation and returns to it. The loops are white and the core is `systemBlue`'s dark
  value (`#0091FF`), on ink (`#26262B` to `#0E0E11`; `#17171A` where the ground is one color). In one color the shape alone
  carries it. The loops stay closed: opened, they read as a feed icon. The sparkles icon marks a bot's
  thinking and Quick Ask, never the app.
- App icon: the mark on ink, as on the welcome screen; inset and rounded on the Mac, full
  bleed on iPhone and iPad, where the system rounds it. On Android it is an adaptive icon the launcher cuts to its own
  shape, with a one-color layer for themed icons; notifications and the Mac's menu bar carry the mark alone, in one color.
- Labels stand over what they name: a field's of one line or several, a segmented control's, a bar's and a chart's; only in a settings row with a pointer does the label
  stand before its segmented control. A field whose section
  title says the same shows none, and screen readers still hear it.
- In a group every row's icon, avatar, letter or picture takes one lane, so all titles start on one line. A title on one line ends in "…"
  before what stands at the row's end.
- Icons: one family (Lucide outlines, 24-unit box, stroke 2) through `Icon`, tinted from tokens (white on the Mac
  Settings category tiles). Never glyph characters.

## Language

The app speaks **English** and **Simplified Chinese**. It shows the first of the device's preferred languages it has, else
English, until you choose one in **Settings → Look and Language**. Traditional Chinese devices show Simplified Chinese
(Traditional is **Later**).

- **One file per language** holds every text the UI shows; no screen holds text of its own. A language that lacks a text,
  or takes other parameters than English does, fails the tests.
- **Whole sentences.** A text is never put together from translated pieces: where only the device or a count differs, each
  form is its own text ("on this Mac", "on this iPhone"; one task, several tasks).
- **Dates, times and numbers** are in the language of the text around them, with the device's regional formats where its
  region is of that language. **Time Format** in **Settings → Look and Language** writes every time the app shows on a
  12-hour or a 24-hour clock instead of the region's. Text a bot or a page wrote stays as written.
- **Chinese copy** is written, not translated word for word: full-width punctuation in sentences, none after titles and
  buttons, a space between Chinese and Latin words or digits, 你 rather than 您, and Apple's own terms for what the system
  names (访达, 钥匙串, 面容 ID).
- **Names stay as they are**: Divergent, Jarvis, the names of bots, models and services. Each language is listed by its own
  name (English, 简体中文). The tokens a model uses stay "token"; 令牌 is only what signs in.
- **One term for each thing**:

  | Term | Chinese | Term | Chinese |
  | --- | --- | --- | --- |
  | Assistant | 助手 | Bot | 机器人 |
  | Thread | 对话 | Board | 看板 |
  | Task | 任务 | Routine | 自动化 |
  | Note | 笔记 | Vault | 资料库 |
  | Persona | 个性 | | |
  | Fact | 记忆条目 | Skill | 技能 |
  | Room | 讨论组 | Handoff | 转交 |
  | Approval | 审批 | Grant | 授权 |
  | Allow, Deny (an approval) | 允许、拒绝 | Always Allowed | 始终允许 |
  | Go Ahead, Ask If Unsure, Always Ask Me, Read Only | 直接执行、不确定时询问、始终询问我、只读 | Advanced | 高级 |
  | AI Service | AI 服务 | Answer Quality | 回答质量 |
  | Best Answers, Balanced, Lowest Cost | 最佳回答、均衡、最低费用 | What Bots Can Do | 机器人能做什么 |
  | Spending | 花费 | Daily Limit | 每日限额 |
  | Take Turns, Live Conversation | 轮流对话、实时对话 | While You're Away | 离开时 |
  | Model tier | 模型档位 | Fast, Smart, Cheap, Classifier | 快速、智能、经济、分类 |
  | Model provider | 模型提供商 | Key, token (to sign in) | 密钥、令牌 |
  | Server | 服务器 | Space | 空间 |
  | Administrator, Administration | 管理员、管理 | Budget, Allowance | 预算、额外额度 |
  | Lock, Unlock (a space) | 锁定、解锁 | Device note | 仅限本机的笔记 |
  | Relay | 中继服务器 | Add a device | 添加设备 |
  | Invitation | 邀请 | Starter setup | 初始配置 |
  | Recovery code | 恢复码 | Dataset | 数据集 |
  | Location | 定位 | Keep Running | 保持运行 |
  | Quick Ask | 快速提问 | Local shell | 本地 Shell |
  | Artifact | 页面 | Worker | 后台助手 |
  | Citation, Cite | 引用 | Passage | 引文 |
  | Pin, Unpin | 置顶、取消置顶 | Archive | 归档 |
  | Library | 收藏库 | Suggested for Persona | 建议加入个性 |
  | Primary bot | 主要机器人 | Available To | 可以使用的机器人 |

- **Permission prompts** follow the device's language, which the system chooses, not the one chosen in the app.
- **What Face ID, Touch ID or the password is asked for** is in the app's language. Where it names what is saved, run or
  added, the native side writes it, never the UI.
- **Errors of the native side** are English in its logs and to the model; the UI shows each in its own language, and the
  tests fail on one that has no text. The system's own words in them stay as they are.
- **Bots** answer in the language you write in, whatever the app shows.
- **What the agent says itself** (answer steps, approval titles, schedules, notices, refusals, tool groups) is a text's
  key and its values, times and weekdays among them, which the UI writes in its own language, so each device reads its
  own. The model and the logs read the same text in English. What a person or a model wrote, and what
  another program answered, shows as it is.

## The `ui` layer

The app's components come from **nsh-ui**, NSH's component library
([Dependencies](ARCHITECTURE.md#dependencies)): buttons, badges, spinners, separators, menus, dialogs, fields, switches,
checkboxes, tabs, toggles, selects, sliders, number and date fields, cards, items, avatars, tooltips and toasts. Their look
is the theme's tokens; a screen chooses a variant and a size and never restyles one. The words the library says by itself
("Loading", "Close", the names of months) are the app's, in its [language](#language). Buttons take five variants: default
(the one commit of an area), secondary, outline (Cancel, a choice offered), ghost (a quiet or inline action) and destructive.

The `ui` layer holds what the library leaves to the app, of two kinds.

**Compositions** of the library's components that repeat: `IconButton` (an icon of the app's, its name in a tooltip; 44pt
under a finger), `TextField`, `TextArea`, `SearchField` and `InlineField` (one line that adds an item), `SettingSwitch` and
`CheckItem` (with the haptic a phone answers with), `Segmented` (one of a few options: the segmented list, heard as a radio
group), `Filters` (a row of pills: which kind of thing a list shows), `Picker` (one of many options), `NumberStepper`,
`ValueSlider`, `DateField`, `Group` (an inset grouped section: title, one card of rows divided by hairlines, note), `Row` (its
row: icon tile or icon, title and detail, trailing `value`, chevron or action, in fixed lanes; all of it the button when it
opens something), `EmptyState`, `ProgressBar`, `KeyValue`, `StatusDot`, `MenuItem` (with an icon or a bot's avatar),
`TitledDialog`, `FormSheet` (a short form with one commit: a dialog with a pointer, a page sheet on phones), `BotAvatar`,
and `TitleButton` (a page's title that is a button, with the bot's avatar and a second line for whose page it is; a chevron
says when it opens a menu) with `PlaceTitle` (the same words, not a button).

**What the library lacks**, drawn with the theme's tokens: glass (a material for `IconButton`, `TitleButton` and `GlassBar`),
`Icon`, `Pressable` (content that is itself the button: a card, a tile's head, a suggestion), `ScrollEdge` (the fade under
what floats), `ContentSheet` (on phones, a few things about what was pressed, in a sheet as tall as they are), `KeyField`
(the native field a key is typed into, in the frame of the library's fields), `PageEditor` (a document's text, which scrolls
by itself), `CodeScanner` (a square of the camera's picture that reads a pairing code or an invitation, or why there is none,
with **Open Settings** when the camera is off for the app), `Disclosure` (a titled trigger over a region whose height springs
open; the chevron turns), `ChatRow` (a row of the list of bots: avatar, name, the last thing said, time and unread dot;
`compact` in the sidebar), `ChatHead` (a bot pinned to the top of the phone's list: its avatar over its name), `ResultRow` (a
row of [Search](#search): avatar, or an icon with the bot's avatar on its corner, title, time and one line, the match marked
in one of them), `LookPicker` (the [avatar picker](#bot-avatars)), `IconTile` (a Settings category's colored tile), `Metric`,
`Markdown`, `Arrive`, `Appear` and `Reflow` (a card that comes, a button that takes its place, a view that changes height),
`TickRail` (a column of short ticks in the margin of a long page, one per place to jump to, with a preview card: the
[message rail](#message-rail)), `Chart` (line, area, bar, dots, heatmap or donut: lines take the range of their values and go
straight from one to the next, bars start at zero) and `Ring` (progress as a ring or gauge).

**The system's own** stay the system's: alerts, page sheets, and the menus of phones (`ActionMenu` behind a button,
`ObjectMenu` for a held finger), where a pointer gets the library's popup.

Charts take `chart-1` … `chart-5`, five steps of one blue, in an order that keeps neighbors apart (the middle, the darkest,
the lightest, then the two between); never cycled, the rest is Other. Every series is named with its value, so none is told
by color alone; status colors stay for status. Features never style controls themselves.

## Artifacts

An artifact's views are data ([Artifacts](architecture/artifacts.md#views-a-declarative-vocabulary)); the app
draws each node from the `ui` layer, so a bot-made view looks like the rest of the app and cannot bring colors, fonts or
radii of its own. Tones map to the status tokens (`accent` → `primary`, `success`, `warning`, `danger` → `destructive`,
`muted` → `muted-foreground`). Embeds are cards with the artifact's icon and title on top.

### The Board

What you do there, most often first: glance at the pages you keep and tick or log something on them, find another page,
arrange them. Each has its place, and nothing shows twice.

- **The grid.** The pinned pages, in your order, and nothing above them but Search, once there is one. Two columns on
  phones; with room, two to four of at least 250pt, in a page as wide as 1080pt; one on a phone from one and a half
  times the usual text size. A small tile takes one column, a medium one two, a large one all of them; tiles beside
  each other are equally tall (a chart that ends one sits at its foot, up to 128pt tall), and a small tile fills a gap
  an earlier one left. Small and medium show the `card` view, large the `page` view when there is one, else the card.
- **A tile** is its icon and title, then its view. Its summary shows under the title only when the view doesn't already
  say it: a view that leads with a number (`Metric`), or that shows the summary itself, goes without. A tap anywhere but
  on a control opens the page. A tile carries no buttons of its own: a held finger or a right click brings its menu (Ask
  About This, its size, Move Up, Move Down, Unpin, Archive), the system's on iPhone and iPad. With a pointer a tile drags
  to another's place.
- **More Pages**, under the grid: the pages that aren't pinned, latest first, each with a pin that puts it on the Board.
  **Archived** folds under them. With neither, the page ends with the grid.
- **Search** heads the page from eight pages on. While it holds words, the pages they match take the grid's place, pinned
  and archived ones included.
- **Edit**, in the header, turns the grid into a list: each pinned page with a minus that unpins it, its size (S, M, L)
  and a grip that drags it to another place, a line showing where it lands; then the other pages, each with a plus. Done
  goes back to the grid.
- **New Page** (+), in the header, lists the kinds of page there are; choosing one opens the Thread with the request
  begun in the composer. The bot makes the page, never a form. A Board with no pages shows the same kinds as its first
  step.
- Tiles whose `List` has `columns` keep that many side by side while each has room (84pt for numbers, 144pt for the
  rest).

### The Library

What was shared in a bot's Thread and can be opened again, in one list: the **photos** and **files** you attached, and the
**links** said there, by you or by the bot. The pages the bot made are on its Board and its notes in Notes; the Library is for
finding what you half remember.

- **One list, the latest first**, under **This Week**, **This Month** and **Earlier**. A link is there once, dated by when it was last
  said; a photo or a file by when it was sent. Sixty rows show at a time, then **Show More**.
- **A row** is the thing's icon, its title, what it is and when. A link shows the words it was linked with, or its address
  without `https://`; its second line is the website, and its icon the website's first letter on a quiet tile. The app
  never asks a website for its icon: opening the Library would tell every site in it. A small picture stands for a photo.
- **A press** opens a photo or a file in [its sheet](#attachments) and a link in the browser. **A long press**, or a right click, on a link offers **Show
  in Thread**, which opens the message it was said in, and **Copy Link**.
- **The star** at a row's end keeps it at hand under **Starred**. Stars are the bot's, the same on every device.
- **All, Media, Links, Files, Starred** (`Filters`) choose what shows, Media being the photos and Files the documents, and the
  search field above them narrows it by name, words and address.
- A Library that didn't load says why, with **Try Again**, and loads by itself once the server is back.

### Attachments

- **In the composer** each file waiting to be sent is a chip above the text: a photo's small picture or the document icon, its
  name, and ✕ to take it out. A message can be files alone. They stay with their bot's draft, and are back when sending fails.
- **In a sent message** the files are chips above the bubble, by name.
- **A press** on either opens its sheet (a dialog with a pointer): the photo, or the document's text. A draft's also offers
  **Remove from Message**.
- **A PDF** opens a sheet before it is attached: its pages, each with a check, its number and the start of its text (a press
  shows all of it), **Recognized** on those read from a picture, and which pages have none. It counts the chosen text against
  the most a message takes, and **Attach Text** waits until it fits. A spinner shows while the PDF is read.
- What can't be attached says why in a message, and the other files chosen with it stay.

## Navigation and Settings

- **The app opens in a Thread**: on a phone (and in a compact iPad window) that of the bot it last showed, and the first time that of the
  [primary bot](architecture/bots.md#the-primary-bot). An app the system closed in the background never comes back as
  another bot.
- **A phone has one line of pages, each about more of one thing.** [The list](#the-list-of-bots) of bots and rooms is the
  first. A bot's Thread stands above it, its page above the Thread, and each of its places (Library, Board, Tasks, Notes,
  Routines) above its page. So a place is always reached through its bot, and whose it is never has to be read elsewhere.
- **The Thread's header** has Back, with the number of bots that have something new, the bot's avatar and name in the middle,
  which lead to [its page](#managing-bots).
- **Back, and a swipe to the right, go to where the page was opened from.** That is one rule for every page, the system's. In a
  Thread a swipe that starts on a message of yours [replies to it](#replying-to-a-message) instead; from the screen's left edge, and on
  anything else, it goes back.
- **The Mac and a wide iPad** have Search, the bots, the rooms and the places of the bot shown in the sidebar, with up to eight pinned
  pages by name; a place replaces the one that shows. The Board is a place like Tasks and Routines, never pushed from the Thread header.
- **Rooms** belong to no one bot. They follow the bots in the list, and a room also opens from the handoff items in the
  Thread that came from it.
- **Returning to the Thread** from a page above it keeps the Thread where you left it: at the latest message if you were there,
  at your reading position if you had scrolled up. Choosing a bot in the list opens its Thread at the latest message. What you
  wrote and didn't send waits in its bot's composer until the app quits. A tap on the status bar never scrolls the Thread to its top.
- **Settings** holds what belongs to the person and all their bots, and what belongs to this device; what belongs to one bot is
  on its page ([Managing bots](#managing-bots)). It is written for someone who has never heard of an API key: a category is
  named for what it does, a choice says what happens, and what needs a technical word waits in **Advanced**. It is one
  catalog on every device, in clusters without titles:
  - **The assistant**: **AI Service**, **Answer Quality**, **What Bots Can Do** and **Spending**. Each has a line under its
    name with how it stands ("Provided by Sam's server", "Balanced", "$3.10 of $10 this month").
  - **You and your data**: **[Devices](#devices)**, **[Vault](#vault)** and **[Privacy](#privacy)**.
  - **The app, on this device**: **Notifications**, **Voice** (iPhone), **While You're Away** (away mode, for all devices),
    **Look and Language**, **Home Screen and Search** (iPhone, iPad: the Board widget, Live Activities on iPhone, Spotlight)
    and **Quick Ask and Shortcuts** (Mac). A row shows its state as a value where it has one (On, Off).
  - **[Administration](#administration)**, for the administrator only.
  - **[Advanced](#advanced)**, alone.

  A category is visible only where it applies. What is kept on this device alone says so in its group's note; everything else is
  the same on all of a person's devices. Phones push each category. Paths are written **Settings → Category → Item**, as
  **Settings → What Bots Can Do → Health**.
- **Set by your administrator.** A setting someone's administrator decided shows its value and those words, without a control
  that does nothing. A choice they no longer allow stays listed, dimmed, with the reason.
- **Without a connection** a page of Settings shows what it last knew, and its controls wait, with one line on top that says so.
- **What needs you comes first in Settings.** Until setup is done, **Finish Setting Up** leads the page: **Save Your Recovery Code**, **Connect an AI
  Service** (where the administrator provides none), **Choose What Bots Can Do**, **Turn On Notifications**, with one primary button on the step that matters now and
  a check on each finished one. It can be left and taken up again, and goes once all are done. Later, a line shows in the same place only
  while something is wrong (a refused key, notifications off, an MCP server offline, a limit reached), with the
  button that fixes it; it leaves when it is fixed.
- **Search Settings** finds the setting itself, by its name, by what is in it or by its technical name ("API key" finds AI
  Service, "MCP" finds MCP Servers). A result has its category under its name, and opens the page at that setting.
- **Connectors and admin changes.** Connectors are added only in Settings, never by a tool; adding one is its first-use
  approval. Every admin change made in Settings (adding or changing a connector or its policy, keys, webhooks, the
  local shell, a persona) asks for device authentication (Face ID, Touch ID, passcode or account password) when saved.
  Every connector's page (each MCP server, each SSH host, each group of the device's tools) has **Before Changing
  Anything**, its write policy as three rows with a check, each with a sentence: **Go Ahead** (makes the change without
  stopping to ask), **Ask If Unsure** (goes ahead only when it clearly matches what you asked for) and **Always Ask Me** (shows
  you the change and waits for Allow). An SSH host also offers **Read Only**. A group whose every action always asks says so
  instead of offering a choice. The policies and their defaults are in
  [Trust](architecture/trust.md#policy-matrix).
- **Mac Settings window**. Its sidebar is a column of the window, flush to its edges on
  `sidebar` with a hairline beside it, as System Settings (traffic lights at the top). It holds Search Settings, what needs
  you, and the categories in their clusters, separated by space, each with its colored tile (`IconTile`); the
  selection takes `sidebar-accent`. The detail shows the selected category under a toolbar of back and forward (a
  capsule) and its title, on `background`, in cards and groups, as System Settings. The pages a category opens stay in
  this window: it has its own navigation stack, separate from the main window's, and back and forward walk everything it
  showed.
- **Look and Language** (every device): one group of three rows, as in System Settings: **Appearance** (Automatic, Light
  or Dark), **Language** (Automatic, English or 简体中文) and **Time Format** (Automatic, 12-Hour or 24-Hour;
  [Language](#language)). Each row has its name, a detail where the choice needs one, and a segmented control. With a pointer
  the control stands at the row's end, all three of one width; under a finger it goes below the words, as wide as the card.
  All are kept on the device, as the group's note says, and applied before the windows open.
- **Quick Ask and Shortcuts (Mac)**: **Quick Ask** (Open…, and the **Global Shortcut** switch for ⌥⌘J, off at first;
  when another app holds the keystroke, the row says so and the menu bar still opens Quick Ask), then **Shortcuts in
  Divergent**, the app's own keystrokes (⌘1–⌘6, ⌘F, ⌥⌘↑ ⌥⌘↓, ⌃1–⌃9, ⌘,) for reference.
- The other categories have their own sections: [AI Service](#ai-service), [Answer Quality](#answer-quality),
  [What Bots Can Do](#what-bots-can-do), [Spending](#spending), [Voice](#voice) and [Advanced](#advanced).
- **The welcome screen (every device)**: before the device belongs to a space, it shows the mark, one line saying what
  Divergent is, and what to do, each a `ChoiceCard`:
  - **I Have an Invitation**: scan or paste the link, then the PIN, then [the joining sheet](#joining)
    ([Invitations](architecture/invitations.md#joining)).
  - **I Have Divergent on Another Device**: scan or paste its code; a link there leads to **Use My Recovery Code**
    ([Adding a device](architecture/devices.md#adding-a-device)).
  - **Set Up a Server** (Mac: on this Mac; elsewhere, what a server is and what it takes)
    ([Setting up a server](architecture/server.md#setting-up-a-server)).

  A scanned or opened link skips the welcome screen and goes straight to its sheet. No key is ever asked for here.

### Connection

The app is quiet while all is well, and never blocks what can be read.

- **Connected** shows nothing. **Connecting** shows nothing for two seconds, since the copy is there already.
- **Not connected**: one line under the Thread's header and on top of each place, **Offline · Updated 14:05**, muted, in words for
  the reason where it is known ("No internet on this iPhone", "Can't reach Sam's server"). It is never a dialog or a toast.
- **Unlocking…** takes that line after the server restarted, and goes by itself. **Your bots are locked**, with **Unlock**, stays after somebody
  chose **Lock Now**.
- **A server that isn't to be trusted** says why in the same place: an older copy of the server answered, or its list of devices isn't one
  your devices signed. Nothing is sent to it.
- **A message waiting to be sent** is a bubble at reduced strength with a clock and **Waiting to Send**. A press offers **Edit**, **Copy** and
  **Remove**. It takes full strength in place when the server has it.
- **An action that needs a connection** is dimmed and says so when pressed. Allow and Deny on a card do too.
- **Update needed**: when the app and the server can't speak to each other, the line says which of the two to update, with
  **Update** where this device can.

| Change | Motion | Reduced motion |
|---|---|---|
| The connection is lost or back | The line's height eases in or out with the layout, `base` | At once |
| A waiting message is taken | The bubble comes to full strength and the clock goes, `fast` | At once |
| Changes arrive after a while away | The Thread takes them at once, at the reading position if you had scrolled up | Same |

### Joining

A sheet of three steps that reads as a letter, not a form: **Who runs this server** (its name, the administrator's, and the
table of [who can see what](architecture/trust.md#who-can-see-what), whole and in plain words), **What you get** (the monthly
budget, and the starter setup in full), and **Join** (primary, which authenticates). Then **Save Your Recovery Code**: the code in
four large groups, **Copy** (marked as a secret, so that keyboards and clipboard managers don't show it), **Save to a File…**, what it is for and that nobody can replace it, and a check of two groups.
**Later** is offered once.

### Whose page it is

Every bot has a Thread, a Library, a Board, Tasks, Routines and Notes of its own, so a page that is one bot's says which, in
its title.

- **The Thread** is named after its bot: its avatar and name. **Library, Board, Tasks, Routines and Notes** have the
  bot's avatar, the place's name and the bot's name under it. A page opened from one of them (a note, a task) keeps its own
  title, with Back to the place that says it. [Search](#search) is no one bot's: each of its results says whose it is.
- **On a phone** the Thread's title, the avatar and the name alone, opens [the bot's page](#managing-bots). A place's title is
  no button: Back leads to that page.
- **On the Mac and a wide iPad** a place's title opens a menu (a chevron says so): the bots as [the list](#the-list-of-bots)
  has them, the one shown checked,
  then **About <name>**. A place opened from Search, above its results, has Back instead of the menu, and the bot's name after its
  own. **Choosing a bot stays in the place**: from Notes its Notes. The place starts anew, so nothing typed
  or opened in one bot's shows in another's. A press on a bot in the list goes to its Thread instead. The Thread's title opens
  and closes the bot's [details](#managing-bots), for the sidebar has every bot one click away.
- **With one bot** nothing needs telling apart: places have plain titles.
- **Without a connection** a page this device has a copy of stays readable. One it hasn't says **Not on this device yet** and that
  it opens once the server is reached, instead of looking empty.
- The title keeps to the bar's height: its text grows no further than the system's own bar titles do.

| Change | Motion | Reduced motion |
|---|---|---|
| The title pressed | phones: the glass answers the finger, or it dims where there is none; a wash with a pointer. A phone's leads to the bot's page, the system's push; with a pointer the menu is a popup growing from the title | wash or dim only |
| Another bot chosen in a place (the Mac, a wide iPad) | the place becomes the other bot's at once | same |

### Message rail

The Mac only. A column of short ticks in the margin left of the Thread's column, one for each of your messages loaded
in the Thread, in order and evenly spaced: a way back to something you asked without reading past every answer.

- **The tick of the message you are reading** is in the foreground color, the others `faint`: the last one at the end
  of the Thread, otherwise the message whose answer is at the top of the view. The rail rests at half strength and
  comes to full while the Thread scrolls or the pointer is on it.
- **Under the pointer** the nearest ticks lengthen, and one card beside them shows the message on one line, a
  [citation](#citing-an-answer) in it as its passage in quotes, and the start of its answer on up to three (for the
  message being answered, what is written so far). The card is on `popover`, takes no pointer, and stays while the
  pointer moves along the ticks, changing in place.
- **A click** scrolls the message to the top of the view, its answer under it. **A drag** along the rail goes to each
  message as the pointer passes it, and follows the pointer off the rail too. The wheel over the rail scrolls the Thread.
- **When it shows**: from three messages, and only where the margin has room for it; a narrow window has none. Its
  place doesn't change with what is above the composer. Ticks sit 9pt apart, closer (down to 4pt) when there are many;
  past that the rail follows the message you are reading, and holds still under the pointer.
- **From the keyboard**: **Previous Message** (⌥⌘↑) and **Next Message** (⌥⌘↓) in the Go menu, at any window width,
  dimmed while another place or page covers the Thread. They work from the composer too, which has the caret when the Thread opens. Partway through an answer, Previous goes first to the message
  it answers; Next past your last message goes to the end. The ticks are buttons named by their message for screen
  readers, but not stops of the Tab key.

### Times in the Thread

- **Under every message**, yours and the bot's, on every device: the day and time (**Yesterday, 7:47 PM**), small and
  muted. It is at the right under yours, and beside Copy and Reply under an answer, in the room that row keeps while the
  answer streams, so the Thread doesn't move as it lands. A message still waiting to be sent says that instead.
- **A swipe to the left** on a phone or a tablet moves the rows aside and shows when each was sent or came, at the right
  edge, halfway down the message (not counting the line under it). Let go, and the rows come back. Up or
  down still scrolls, a swipe to the right still replies or goes back, and a table wider than the column scrolls under the finger instead.
- A row whose time isn't known shows none.
- **A card has no time under it**: the swipe shows that, as for any row. A [routine](architecture/app.md#cards)'s card says
  when the routine runs while that is still to come or repeats, and not once a routine for one time has run.

## Motion tokens

| Token | Value | For |
|---|---|---|
| `instant` | 120ms | hover wash |
| `fast` | 180ms | press, state color |
| `base` | 240ms | glyph swap, selection |
| `slow` | 360ms | a message or card arriving |
| Distances | 4 / 8 / 16pt | label rise / message rise / card rise |
| Scales | press 0.97, a glyph taking another's place from 0.6 | |

Easing: ease-out entering, ease-in leaving, ease-in-out between places. What a finger moves, and what changes its size or
place, moves on a spring without overshoot. Reduced motion: everything instant.

Every motion the app draws is one of these. The component library's controls, menus, dialogs and toasts bring their own, and the
system its own (page transitions, menus, alerts, sheets on iPhone and iPad); all of them honor reduced motion. A width or a height never takes a transition, which would jump: a bar's fill moves along its track, and
a view that changes height is laid out again with a layout animation.

## Motion inventory

### Thread

| Change | Motion | Reduced motion |
|---|---|---|
| The app opens | the header and the composer stand on the page's ground until the agent has sent the Thread and the state its cards draw from; then the Thread fades in once, `slow`, already at its latest message. The greeting shows only for a Thread known to be empty. A spinner takes the ground after 1.5 s | the Thread appears |
| A Thread's rows are measured, or an approval comes above the composer, in its first second | the end is followed at once, never scrolled to | same |
| Send / icon buttons pressed | the library's press, 0.97 | no scale; wash only |
| Buttons and rows hovered (desktop) | `hover` wash in, `instant` | same |
| Send ↔ Stop while a run works | The button that comes grows in from 0.6 and fades in, `base`, settling; the other goes at once. When a draft makes Send active, keep a separate Stop next to it. | Instant swap |
| Your message sent | rises 8pt and fades in, `slow`, ease-out (only rows that arrive while the screen is open; a recycled cell plays nothing) | appears |
| Answer arrives | fades in rising 4pt, `slow` | appears |
| Show or hide steps | An answer's "N steps" sits above its text, where the live trace folded while it streamed. The disclosure chevron turns a quarter (`fast`, ease-out, as every `Disclosure` does; snaps with reduced motion) and the list reflows immediately. Open one answer at a time. Scroll just enough to reveal the steps while keeping their toggle in view. Pause following until the reader closes the steps, jumps to the latest or sends. | Same |
| Answer streaming | text grows in place, drawn as the landed answer is (Markdown with `streaming`: an open `**` shows as if closed; a table waits until its `| --- |` row is complete, never showing its `|`s) | dot rests |
| The answer lands | it takes the streamed text's place exactly: "N steps" above at the trace header's height (a reply with no steps streamed with no header), the room of its Read Aloud and Copy row already kept below the streaming text, and the empty working footer takes no height, so a Thread following its end does not scroll; no entrance fade | same |
| The live header's label changes | label fades in rising 4pt, `fast` | instant |
| Live progress (a run is going) | a breathing dot leads what it is doing and the elapsed seconds, which tick in place; the running step's icon is a turning spinner and its own seconds tick beside its label; a new step rises 4pt and fades in, `slow` (rows there when the trace opened just show; a row the run drops and brings back, as after the agent restarts, is new again, with a new clock); older ones fold into "N more steps", which opens and closes the rest, reflowing at once | dot rests; static spinner icon; steps appear |
| The model's thinking streams | a card three lines tall from the first word to the last keeps its newest words at the bottom; older lines move up inside it and fade out at the top (a mask). It stays, with the last words, while tools run, and goes when the answer starts, so streaming thinking never moves your message | same |
| The answer starts streaming | the trace folds to its "N steps" header above the text, at once. The answer keeps the height the trace had (its folded height, when the reader opened all steps) until its text fills it, so your message doesn't drop; the landed answer keeps it too, until another row comes after it, a new run starts or the reader leaves the Thread | same |
| Passage cited | the selection clears; the chip appears at the caret with a selection haptic on phones, and the composer grows as with any text | same |
| Citation chip pressed | wash + scale 0.97, `fast`; its sheet comes up, as tall as what it holds: the system's own on iPhone and iPad, with its grabber, which follows the finger and lifts itself over the keyboard (a dialog with a pointer) | wash only; the system's |
| Go to Message | the sheet closes, the Thread goes to the passage at once and marks it for 3 s | same |
| Load Earlier pressed (the top of a Thread that goes further back) | its spinner turns; the earlier messages take their place above and what you were reading stays put | static spinner icon |
| Copy answer, Copy table, Copy code pressed | the glyph becomes a check for 1.5 s, which grows in over `base` as every icon button's new glyph does (code blocks use the text view's own copy control). Tables copy as tab-separated rows and scroll sideways when wider than the column | same |
| A run fails | the explanation and Try Again replace the trace, with the Settings category that fixes a refused key, a quota or a missing model beside it; Try Again shows a spinner until the run starts | static spinner icon |
| Card arrives (any [card type](architecture/app.md#cards)) | rises 8pt and fades, `slow`, once and only when it comes while the Thread is open; the cards a Thread opens with, those Load Earlier brings and a card that changes are just there | appears |
| Task card status changes | badge color crossfade, `fast` | instant |
| Approval card appears / leaves | slides up 16pt and fades in, `slow`; leaves `base` | appears / disappears |
| Decision answered | options fade to disabled, `fast` | instant |
| Read Aloud ↔ Stop Reading | glyph swap like Send ↔ Stop, `base`; a spinner turns beside it while the audio loads | instant swap; static spinner icon |
| A rule suggested for the Persona is answered | Add / Dismiss give way to "Answered" | same |
| Keyboard opens | the composer follows the keyboard (system) | same |
| List grows at the end | the list stays at the end while you are there; the Thread also returns it to the end after any change while you read there (an approval card leaving as rows arrive) | same |
| You send a message | the list scrolls to it (animated), then follows the answer | jumps |
| Jump to Latest appears (scrolled more than 80pt from the end) / leaves | a down-arrow icon button, named Jump to Latest (Follow Reply while reviewing a live answer) for screen readers, in a separate row of the dock above the composer keeps messages unobscured. While reviewing a live answer, reserve this row with Follow Reply before the end scrolls away. The button rises 4pt and fades in, `slow`, ease-out; leaves at once as you reach the end | appears / disappears |
| Swipe to the left on the Thread ([times](#times-in-the-thread)) | the rows follow the finger until the times are in; let go, they come back on a spring without overshoot | they follow the finger, and are back at once |
| Swipe to the right on a message of yours ([reply](#replying-to-a-message)) | the message follows the finger, up to 72pt; the reply icon fades and grows in from 0.6 behind it, beside the finger, whole at 56pt, with one light haptic there. Let go past that, the message goes back on a spring without overshoot and the field takes the focus; short of it, it only goes back | it follows the finger, and is back at once |
| A reply appears above the composer's field / is cancelled or sent | rises 4pt and fades in, `slow`, as the capsule grows; leaves at once. Another message chosen takes its place in it at once | appears / disappears |
| Pointer moves along the [message rail](#message-rail) (Mac) | ticks lengthen by distance from it and shorten behind it, `instant`, ease-out (a transform, never layout) | lengths change at once |
| The rail's preview card appears / changes / leaves | fades in, `instant`; then its text and place change at once, with the pointer; leaves at once | appears |
| The rail wakes (scrolling, pointer on it) / rests a second after | opacity between half and full, `base` | instant |
| A tick clicked, ⌥⌘↑ or ⌥⌘↓ | the Thread scrolls to the message (animated); while dragging along the rail it jumps, following the pointer | jumps |
| Jump to Latest pressed | the library's press; the list scrolls to the end (animated) | no scale; jumps |

#### Citing an answer

A citation is a chip among the words of a message: a quote icon and the passage on one line, cut short at 220pt. In the
composer it is the accent on `primary-wash`; in your sent message it is `bubble-foreground` on a translucent wash of
itself. An icon of a message with text says it has a comment. The chip's sheet shows the passage in `foreground` among
the words around it in `muted-foreground`, behind an accent bar. Selecting text never shows buttons of the app's own:
**Cite** and **Copy as Markdown** are items of the system's selection menu. On iPhone and iPad it is **Cite**, **Copy**,
**Copy as Markdown**, in that order and with nothing else, so all three show at once; elsewhere it is **Copy**, **Select All**, **Cite**,
**Copy as Markdown**.

#### Replying to a message

- **On phones and tablets** a swipe to the right on a message of yours replies to it. It starts anywhere on the
  message's row; the row's 16pt margin and the screen's edge stay the system's, for going back. Up or down still scrolls.
  Answers, cards, steps of a run that is going, failures and messages still waiting to be sent take no such swipe.
- **Without a swipe**: every answer has a Reply button beside Copy. A message of yours
  has **Reply** in its right-click menu on the Mac, and as an action for screen readers on phones.
- **In the composer** the reply is one line on `fill` above the field: a turned arrow, **Replying to <name>** (or
  **Replying to yourself**) with the message's text cut short, and a cross that cancels. A room's composer has the same line.
- **Once sent** it is a [citation](#citing-an-answer) chip on the first line of your message.

### The list, places and Settings

| Change | Motion | Reduced motion |
|---|---|---|
| A bot, its page or a place chosen on a phone | the system's push; Back and the swipe follow the finger | the system's |
| A page opens with a field that takes the keys by itself (New Note, a new MCP server) | on phones the page comes in first, complete and still but for its own transition; once it stands the field takes the focus and the keyboard rises. A page that slides and the keyboard never move together; [Search](#search) is there at once, so there the keyboard rises alone | the same order |
| A page is opened or closed with the keyboard up (Android) | the keyboard goes down as the page changes; iOS does this itself | same |
| Sidebar place chosen | selection fill moves and the page swaps at once, no slide; hover wash `instant` | same |
| Mac Settings window opens / closes (⌘,, the sidebar's Settings, ⌘W) | the system's window animation | the system's |
| Edit Note / Read Note | the note's source and the note as it reads swap at once, no slide; the button becomes the other's. The title and tags stay above the source, whose text scrolls under them by itself, so a long note is drawn wherever it is scrolled to | same |
| A note changes from what is saved | Save Note takes the accent (⌘S on the Mac); it is dimmed while there is nothing to save | same |
| A note's text takes the caret on a phone / loses it | the [formatting bar](#writing-a-note) rises 4pt and fades in over the keyboard, `slow`; leaves at once, as the keyboard goes | appears / disappears |
| The caret moves into bold text, a list and so on | that tool's icon takes the accent on a wash, `fast`; Decrease and Increase Indent wake in a list | same, at once |
| Mac Settings category chosen, Back or Forward | selection fill and detail swap at once (the content is already there) | same |
| Settings search typed | the results narrow at once; No results when none match | same |
| A line about what needs you, or the setup list, comes or goes at the top of Settings | it fades, `fast`, as the rows below glide on a spring without overshoot, `base` | appears / disappears |
| Appearance chosen | the selection slides to the segment; every window takes the new appearance at once | instant |
| Time Format chosen | the segment as Appearance's; every window's times change at once, in place | instant |
| Language chosen | the segment as Appearance's; every window's text changes at once, in place | instant |
| A dialog opens / closes with a pointer (Done, Escape, a press beside it) | the library's: it grows from its middle as the page behind it dims, and goes back | appears / disappears |
| A message (toast) appears / leaves | the library's: it slides in from the stack's edge with a fade; leaves the way a swipe takes it; the others close ranks | appears / disappears |
| Composer grows with a long draft | the glass capsule grows; the list's bottom inset follows it | same |
| A thing starred in the Library, or its star removed | the star fills or empties at once, growing in from 0.6 over `base`; a refusal puts it back, with a toast | instant |
| A kind chosen in the Library | the list is replaced at once; the capsules change color, `fast` | instant |
| Back to the Thread from a page above it | the Thread shows where you left it, with no scroll of its own | same |

### Tasks, task detail, routines, settings

| Change | Motion | Reduced motion |
|---|---|---|
| Rows pressed | wash + scale 0.97, `fast`; rows in a `Group` wash only (they are flush with the card) | wash only |
| Page push / pop | phones and iPad: the system's navigation transition (the swipe back follows it); Mac: the page swaps in place, no slide | the system's / same |
| A form that opens in place (a key, a bot, a room, a skill, a routine's words) | it fades in, `fast`, as what follows glides down on a spring without overshoot, `base`; it fades out, `instant`, as the rest closes up | jumps |
| Routine paused / resumed | its switch's thumb springs over; its icon and words change in place, `fast` | instant |
| Routine deleted | `AlertDialog` (system), then the row leaves with `LayoutAnimation` `base` | jumps |
| Settings saved | button label swap "Save" → "Saved", rising 4pt, `fast` | instant |
| Away mode started / ended | the form and the "Away until" card swap with `LayoutAnimation` `base` | instant |
| Away length chosen | the selection slides to the segment | jumps |
| A key saved or removed | its field and its "Saved" row swap with `LayoutAnimation` `base` | instant |
| Starting | spinner rotates; stops when the assistant runs | static icon |

### Artifacts: embeds, Board, artifact page, references, `@`

| Change | Motion | Reduced motion |
|---|---|---|
| Embed card arrives in an answer | rises 8pt and fades, `slow` (as other cards) | appears |
| Check / Toggle tapped | the control shows its new state at once (optimistic), box fill crossfade `fast`; a failure puts it back and its message fades in under the card, `fast` | instant |
| A value changes after a tap (count, summary, chart) | text swaps in place; the chart eases to its new values (`Plot` motion, `base`) | instant |
| Row added / removed in a List, Timeline | the view opens or closes to its new height on a spring without overshoot, `base`, cut to it meanwhile, and what follows moves with it | jumps |
| TextField submitted | the field clears; the new row arrives with the list's layout animation | jumps |
| Stepper / Slider changed | thumb or number follows the finger; the value commits on release | same |
| Board tile pressed | scale 0.98, `fast`, settling; a control in it presses alone | none |
| Tile menu (a held finger, a right click) | the system's on iPhone and iPad: the tile lifts over the blurred screen; a popup growing from the pointer on the Mac | the system's / appears |
| Tile dragged (Mac), page dragged by its grip (Edit) | its title follows the pointer in a chip while it dims to 40%; a line in the accent shows where it lands | same |
| Edit ↔ Done | the list, or the grid again, fades in over `slow` where the other was | instant |
| Archived opened / closed | as every `Disclosure` | instant |
| Search on the Board typed | the matches replace the grid at once | same |
| Board: pinned, unpinned, resized, moved | the tiles that stay glide to their places, `base`; the one that goes is gone at once | jumps |
| Interactive page | Only on the full page. Keep Back, Pin, More and Show Card in native controls outside the page. | same |
| Picture of an interactive page on its card | its place is there from the start, so nothing moves; the picture fades in over `slow`, and a newer one takes its place at once | appears |
| Interactive page loading | a spinner in the page's place until its source is read; a failure says why, with Try Again | same |
| Show Card ↔ Show Page | the one takes the other's place at once | same |
| Artifact page push / pop | as every page: the system push on phones, an in-place swap on the Mac | the system's / same |
| More menu (its items are listed once in [Artifacts](architecture/artifacts.md#the-more-menu)) and a tile's menu (size, move, unpin, archive) | the system's menu (`MenuButton`) | the system's |
| Delete | `AlertDialog` (system), then the page pops | same |
| Reference chip pressed | wash + scale 0.97, `fast` | wash only |
| `@` typed in the composer | the suggestions panel rises 4pt and fades in above the composer, `fast`; leaves `instant` | appears / disappears |
| Reference added / removed in the composer | the chip row grows or shrinks with `LayoutAnimation` `base` | jumps |
| Ask About This | the page pops; the composer shows the chip | the system's pop |
| Tab chosen in an artifact's `Tabs` | the underline springs to the tab (`Tabs` indicator); the page opens or closes to the new content's height, `base` | the underline moves, content jumps |
| `Disclosure` opened / closed | its height springs open or shut (`Collapsible` reveal), what follows moves with it; the chevron turns 90°, `fast` | instant |
| `Columns` or tiles reflow (window resized, rotated) | the layout follows the width; no animation of its own | same |
| Kanban card dragged by its handle | follows the finger on the UI thread, lifts to 1.03 with a shadow, `fast`; its lane draws over the others | follows, no lift |
| Kanban card dropped in a new place, or moved from its menu or keys | drawn where it lands at once; the lanes reflow with `LayoutAnimation` `base` | jumps |
| Kanban card dropped where it was | springs back to its place (320 / 32) | jumps back |
| Form sent | the fields clear; a new row arrives with the layout animation | jumps |
| Choice switches a view or a filter | the selection slides (`Segmented`); rows come and go with `LayoutAnimation` `base` | jumps |
| Date field opened | the calendar grows out of its button; on phones a sheet rises with it | appears |
| Kanban card moved to a lane out of view | the lanes scroll it into view, animated | jumps |
| Search typed | rows narrow as each letter arrives, without animation, so typing never waits | same |
| Table sorted by a title | the rows take their new order at once; the title's chevron turns for descending | same |
| Ring or gauge value changes | the arc eases to the new share (`Plot` update, `base`, ease-out) | jumps |

### Setup and editing tools

The Thread offers setup until sending is possible. **Settings → Advanced** opens separate SSH Hosts
and MCP Servers lists. Each editor owns a draft. The assistant owns the saved list. Back discards a draft, Save asks for device authentication and waits for the assistant,
and removal names the affected connection. A new SSH host asks first how to reach it, **From the Server** or **Through This Mac** (on a Mac); from the server its page shows the public key with **Copy** and the host's fingerprint, which **Save** trusts. **Available To** (once there are two bots) is **All Bots** or **Chosen Bots**, a switch per bot that starts
with everyone on, and says when no bot is left; a limited connection's row in the list names its bots. **Settings → Advanced → Skills** lists the skills every bot has, over a form for a new one. On mobile the keyboard follows focus through the fields. On desktop Tab
moves between fields, arrows move through the policy's rows, and Enter or Space activates buttons.

| Change | Motion | Reduced motion |
|---|---|---|
| Open a list or edit a connection, save and return | Native stack push and pop | System setting |
| Load, save, or retry | Spinner while awaiting the reply, status text in place | Static icon |
| Choose a write policy, toggle a tool group | The check moves at once; the switch thumb moves, fast | Instant |
| Add, update or remove | Native confirmation for removal, updated row visible on return | System setting |
| Rows and buttons | Shared hover wash, pressed wash and scale, fast | Wash only |
| Joined, or a device added | The sheet gives way to the Thread when its first view arrives | Instant |
| Scan a code: the camera starts | Its picture fades in over the `fill` it covers, `base` | Instant |
| The camera is off or missing | Words and **Open Settings** take the square's place at once | Same |
| Open or close a key in Settings → Advanced → Keys | Its field opens under the row with the layout eased (`LayoutAnimation`) | Instant |

### Composing, approvals and routines

| Change | Motion | Reduced motion |
|---|---|---|
| Open the attach menu (+) | With a model that takes images, the system's menu on phones (its title says what sending shares), a popup on the Mac: Photo or Document. Without, the document picker opens at once | The system's |
| Attach or remove a file | Its chip appears above the input and the capsule grows; a chip taken out fades and the rest close ranks, `base` | Instant |
| Open an attached photo or document | The system's sheet on phones, a dialog on the Mac; a spinner until the file is read | The system's; appears |
| Start or stop dictating | The microphone crossfades to a stop control | Instant |
| Start or end Talk (iPhone) | The listening controls take the place of the composer | Instant |
| Confirm an approval | Keep the card visible and both buttons disabled until system authentication ends; once answered, the card says Allowed or Denied · sending… until the assistant takes it away | System setting |
| Choose from a routine's menu (Test Now, Edit, Delete…) | The system's menu on phones, a popup on the Mac. Edit opens the fields under that routine, keeping the saved schedule in view | Instant |
| Save a routine | The editor stays open while waiting for the assistant. An error leaves the draft in place | Instant |

### Forecasts

| Change | Motion | Reduced motion |
|---|---|---|
| Forecast arrives | Use the Thread card arrival once. Place, observation time and daily values appear together. | Immediate |
| Choose the weather service | The segmented control highlights the choice. Guidance changes in place. | Immediate |
| Open the source | Use the standard pressed and hover wash and system link handoff. | Wash only |
| Service disappears between saves | Leave the choice visible, show recovery text and offer Open-Meteo explicitly. | Immediate |

### Music in the Thread

A playback result is historical. Use the action in the past tense, followed by the track and artist.
Wrap long names. Keep playlist details secondary and omit missing fields. Never animate a playback
indicator or show controls on an old result. The existing Thread arrival is the only movement.

### Weather in the Thread

Lead with the place and its local time, then current conditions. Each day has a short date (**Today** for the
place's own date), its conditions below, and its low and high at either end of a bar that sits where the day falls among all those shown. Omit missing rain chances so zero
remains meaningful. Keep the provider link underlined in both themes, with the source named for VoiceOver.
A new forecast respects an active draft and the Thread’s existing scroll position. Dragging down dismisses
the iPhone keyboard interactively to reveal more of the card.

| Change | Motion | Reduced motion |
|---|---|---|
| Select a provider | Shared segment selection, disclosure updates in place | Instant selection |
| Saved provider becomes unavailable | Inline explanation and a button to change providers | Same |
| Forecast arrives | Standard Thread insertion and end following | Standard reduced Thread behavior |
| Provider link | Hover or pressed background, visible keyboard focus | Same, no scale |
| Link fails to open | Show the URL below the link | Same |

### Live Activities

Live Activities are opt-in and updated by the app on this iPhone while it runs. The switch in **Settings →
Home Screen and Search** covers runs and approvals; a Live Conversation shows its own while **Keep Going When Locked** is on
([Voice](#voice)). They carry only
counts and a review link. Leave titles, messages and tool details inside the app. A single approval opens review. Two
or more requests direct the user to the Thread. A review link never Allows or Denies by itself: the app shows the exact
action, Allow re-authenticates and Deny needs no authentication.

| Change | Motion | Reduced motion |
|---|---|---|
| Opt in | Standard switch and saved state | System switch behavior |
| Running, waiting or stale | ActivityKit updates the status, elapsed time and review links | System setting |
| Review a request | Open the app and use the existing confirmation dialog | System setting |
| Work finishes or display turns off | Immediate dismissal through ActivityKit | Same |

### The list of bots

The phone's first page, and the top of the sidebar on the Mac and a wide iPad. Each bot has one row: its
[avatar](#bot-avatars) and name, the last thing said in its Thread on one line (**You:** before yours), when (phones
only), and an accent dot while something came that you haven't seen. A bot waiting on you or working says so in the line's
place, in the accent; one with no messages yet shows what it's for. What passes between bots is neither the last thing
said nor unread.

- **On a phone** the page has [Search](#search) (a magnifying glass) at the left of its header and **+** at the right, and Settings at the
  left of its foot, its icon alone on glass over the list (named for screen readers).
- **Pinned bots** stand above the rest, large, each its avatar over its name, with only what it is doing under it; the row they had is
  gone from the list. **Pin to Top** is in a bot's menu and in its page's header. Pins are the
  phone's own, in the order they were made. The sidebar, which has every bot in view, shows none.
- **Order.** The [primary bot](architecture/bots.md#the-primary-bot) first, with a star on its avatar once there is another, then the others by
  when their Threads last moved.
- **The bot shown** is marked in the sidebar on its Thread and on its places alike: its row is selected above, the place's
  below, under the bot's avatar and name. Search has a row of its own over the bots and is marked in the bot's stead, also under a page opened from
  its results, but not under a Thread or a room, whose own row is. The places keep one spot under the list, so they never move as you switch. A phone's
  list stands alone and marks none.
- **A press** opens the bot's Thread. **A long press**, or a right click, offers **About <name>**, **Pin to Top** (phones), **Make Primary** (on any
  bot but the primary one, whose place it takes at once) and **Edit…**.
- **Seen.** Opening a Thread clears its dot, and what arrives while it is on screen never has one. A Thread under
  another page isn't on screen. Seen on one device
  is seen on all.
- **+**, in the sidebar's title bar and the phone list's header, offers **New Bot…** and **New Room…**. The rooms follow the bots under **Rooms**, each with its members, or
  **Discussing…**.
- In the sidebar a room shown is selected in the bot's stead, for it is no one bot's; the places in view stay the shown bot's.

The Thread's title has no running or working state: what the bot is doing shows in the
Thread itself (live progress, the composer, and the line below).
When another bot waits on your approval, one line above the composer shows its avatar and names it with **Review**,
which opens that bot's Thread and never answers anything itself. Voice mode, widgets and Spotlight are the primary bot's
([Bots](architecture/bots.md#the-primary-bot)). A handoff expands to plain text, with no links or action buttons.

| Change | Motion | Reduced motion |
|---|---|---|
| Open a bot or a room | Phones: the system's push; the sidebar's selection fill moves and the Thread swaps at once | The page is there at once |
| A bot moves in the list (a message, made primary) | The rows take their new places at once | Same |
| A bot pinned or unpinned | It is in its new place when the list shows again; from its own menu it moves at once | Same |
| Something new arrives, or is seen | The dot appears or goes at once, with the line's text | Same |
| A long press on a bot (phones) | The system lifts the row and shows its menu; a right click opens the app's menu | The system's |
| Another bot waits on you | The Review line rises 4pt and fades in above the composer, `slow`; leaves at once once it no longer waits | Appears / disappears |
| Switch Thread | Replace history, draft and Board together | Same |
| Open an exchange | Reveal text below its label and point the chevron down | Same, no animation |
| Handoff arrives with empty composer | Dismiss the iOS keyboard to make room | System keyboard behavior |

### Search

One search looks through everything of every bot. It belongs to no bot, so it lives with their list: in its header on a phone, and in
the sidebar's first row, above the bots, on the Mac and a wide iPad (⌘F). No Thread and no place has a button for it.
[What it looks at](architecture/app.md#search) is in App.

- **On a phone** it is a page of its own without a title: the field on glass at the top, with its clear button in it and a round
  close button beside it, and the results under both. Until something is typed it offers the bots under **Recent**, by name,
  the one whose Thread moved last first. On the Mac and a wide iPad it is a place, with the field over the results.
  ⌘F while it shows selects the words.
- **It follows the typing.** Each letter narrows what shows at once: bots and rooms by name, and of the rest what still holds
  the words. What the bots find joins it once typing pauses for a moment.
- **One list, the newest first**, with no headings and no groups. What has no time stands first: the bots and the rooms whose
  names match, then the routines that haven't run yet. A routine is as new as its last run, a task, a note and a page as their
  last change.
- **A row** has a title, when, and one line. A message is titled by who said it to whom (**Rio to you**, **You to Rio**), beside
  the bot's avatar. Anything else has its own name, beside its icon with the small avatar of its bot on the corner.
- **The match is bold in the accent.** Where the name matched, it is marked there, and the line says what the thing is and
  whose: a routine's schedule, a task's status, **Note** or **Page**, then the bot. Where the text matched, the line is
  the words around the match, from a little before it, starting with "…" when cut, after the bot's name.
- **A press opens it where it lives**, turned to its bot, above the results: a message among those around it, a routine in its
  bot's Routines, brought into view and marked, a task, a note or a page on its own page, a bot's Thread, a room. Back leads to
  the results, as they were left, with the words still in the field.
- **Nothing moves under a finger.** The list shows once every bot has answered, or a moment after the first did. A bot that
  answers later is named under the list until then, and its results wait behind **Show More Results**. **Show Older Results**
  adds only to the end.
- **Without a connection** a line over the results says that they are what this device has. A bot that couldn't be asked is named
  under them.

| Change | Motion | Reduced motion |
|---|---|---|
| Search opened or closed on a phone | the page covers the list at once, and uncovers it at once: the two show the same bots at different heights, so a fade between them would show each twice. What it lists fades in, `instant`; the field takes the keys a moment (50 ms) later, once the page is drawn, and the keyboard slides up | all at once, but for the system's keyboard |
| Words typed | with each letter the rows that no longer match go, at once, and the mark moves on; a spinner stands for what hasn't come. Nothing that doesn't hold the words ever stands under them | same |
| Results asked for with Show More or Show Older | they are in their places at once | same |
| A result pressed | a wash, then the system's push; a message is in the middle of its page at once, with a border and a Match label that stay | same |

### Bot avatars

A bot is recognized by its avatar before its name is read: a disc in one of the eight tile colors with the first letter of
its name, or one of fifteen symbols from the app's icons in the letter's place, in white. It stands beside the bot's name in
the list of bots, [the results of a search](#search), [the title of its pages](#whose-page-it-is) and their menu, the bot's page, Always Allowed and a room's messages. The colors identify and never signal a
state. The primary bot carries a star at the disc's corner, `background` on `foreground`, in the list and on its page. Until a look is chosen, the bot a space starts with is blue and another's color follows from its ID, so it stays the
same.
Screen readers skip the avatar; the name beside it says who it is.

**The picker** has one row of colors and two of symbols, the letter first, in the same eight columns. The chosen color
carries a check, and the chosen symbol stands on the chosen color. Choosing one updates the avatar at the head of the sheet.

### Managing bots

**A bot's page** opens from its Thread's title and from **About <name>** in the list. **On a phone it is the way to everything of the
bot's**: under its avatar, name and purpose the first card has its places, **Library**, **Board**, **Tasks** and **Notes**, with
their live state (**2 pinned**, **1 running**, **1 waiting on you**), and **Configure Bot** has **Routines** (**3 on**), **Persona**,
**Memory**, and **Tools and Skills**. Opened from the list it doesn't turn to the bot by itself; choosing a place
does. Its header has the pin.

**In the sidebar layout the page is a panel beside the Thread**, 320pt wide at the trailing edge, so a bot can be changed
while you talk to it:

- **It is about the Thread it stands beside.** **About <name>** turns to that bot, and choosing another bot with the panel
  open shows that one's details. It stays open until closed, by the Thread's title or its own close button. A place or a
  room takes the whole width; the panel is there again back at the Thread.
- **Memory** opens inside it, with Back. From the keyboard, the page that opens has the focus on its first
  button, and closing the panel returns it to the Thread's title.
- **The Thread keeps at least 400pt.** With less room than both need, the details are a page above the Thread instead, with
  Back, and a panel that is open gives way until the window is wide enough again.

Page and panel open with the bot's avatar, name and purpose, then **Message** (primary; not where the Thread is beside it or
one step back), which shows its Thread, and **Edit…**. The name stands under the avatar alone, not in the bar too. What can be changed follows:

- **Persona**, how it speaks and your standing rules, whose **Save** (which authenticates) and **Cancel** show once the text differs: a page of its own on a phone, a field in the panel.
- **Memory**, with what is there (**None**, **3 facts**).
- **Tools and Skills**, one line, for they are the same for the whole space and set in Settings: the same for every bot, or that but for the
  servers and hosts limited to others, by name.
- **Other Bots**: **Ask and Answer Other Bots**.
- **Primary Bot**, with what being primary means and **Make Primary**, or on the primary bot itself **Replace…**, a menu of the others.
- Apart at the end **Remove Bot…** (`danger`), which the primary bot doesn't have.

A Persona typed and not saved
is kept, for that bot, until it is saved, canceled or the app quits. What a bot remembers while you talk shows on its page once
it has answered.

**New Bot** and **Edit…** are one sheet (a dialog with a pointer): the avatar, **Name**, the picker and **What it's for**, which
other bots read. Only the name is required, and a new bot starts with a color no other bot has. The agent's refusal (a name
already taken) shows under the field and keeps the draft. With nine bots, **New Bot…** says that is the most instead of
opening. **Create Bot** opens the new bot's Thread, where it can be written to at once.

**Before its first message** a bot's Thread shows its avatar, its name and its purpose, or an invitation to say what you
want help with. The only bot in
a space also offers four things to ask, for someone new to the app.

**New Room** is a sheet with its name and a switch per bot; one with **Ask and Answer Other Bots** off says so and can't be
chosen. **Create Room** opens it.

| Change | Motion | Reduced motion |
|---|---|---|
| New Bot or Edit opens | The system's page sheet on phones; a dialog fading in on the desktops | The system's |
| A color is chosen | The avatar's color changes over `base`; the check moves at once, with a selection haptic on phones | Instant |
| A symbol is chosen, or the name's first letter changes | No motion: the glyph is replaced at once, as the letter is on every key typed | Same |
| A color or symbol pressed | Its disc scales to 0.95, `fast`; a wash under the pointer | Wash only |
| The bot or room is created | The sheet closes, then its Thread or the room opens | Same |
| About, Persona or Memory opens as a page | As every page: the system push on phones, an in-place swap in the sidebar layout | The system's / same |
| The details open beside the Thread | The Thread takes its new width at once; the panel slides 16pt in from the trailing edge and fades in, `base` | Appears |
| The details close, or give way to a narrow window | Gone at once, with the Thread at its full width | Same |
| Memory or Back in the panel; another bot's details | The panel's content is replaced at once, as the Thread is | Same |
| Persona differs from what is saved | **Save** and **Cancel** appear under the field at once; Save shows its spinner until saved | Static spinner icon |
| Change access | Shared switch feedback | System switch behavior |
| Remove a bot | `AlertDialog` says what ends and that its notes and files stay in Recently Deleted for 30 days, then device authentication; the button shows its spinner until the assistant answers, then the list shows again and a toast says where they went. A window that showed the bot shows the primary one | System dialog; static spinner icon |

### Bot rooms

Keep the member list visible above the messages. A name and a Reply button identify each
bot response. The user’s own messages sit on the right. Every message has its
[day and time](#times-in-the-thread) under it. The composer stays reachable
when history grows, with the selected reply and a clear way to cancel it above the field.
Keep errors and unsent text together. Members share the room, so describe mentions as
choosing who speaks first.

| Change | Motion | Reduced motion |
|---|---|---|
| Open room or choose members | Standard navigation and shared controls | System navigation, no press scale |
| Send or receive a reply | Follow the end of the list when already near it | Immediate scroll |
| Reply to a line | The reply rises 4pt and fades in above the field, in the composer, `slow`; the field takes the focus | Same, at once; system keyboard |
| Stop Discussion | Replace round status with the result in place | Same |

### Writing a note

A note is edited as its Markdown source, and the tools write the marks. They are the same everywhere, in one order:

| Tool | Writes | Keys |
| --- | --- | --- |
| Heading | `#`, then `##`, `###`, then plain again | ⇧⌘H |
| Bold | `**…**` | ⌘B |
| Italic | `*…*` | ⌘I |
| Bulleted List | `- ` | ⇧⌘8 |
| Numbered List | `1. `, counting on from the item above | ⇧⌘7 |
| Checklist | `- [ ] ` | ⇧⌘9 |
| Decrease Indent, Increase Indent | the item with what is under it, out or under the item above; only in a list | ⇧Tab, Tab |
| Link | `[…]()`, the caret where the address goes; around a selected address, where the words go | ⌘K |
| Quote | `> ` | ⇧⌘. |
| Code | `` `…` ``, or a block around several lines | ⌘E |
| Strikethrough | `~~…~~` | ⇧⌘X |

- **On phones and tablets** they are on a glass capsule over the keyboard while the text has the caret, 44pt each, scrolling
  sideways under a fade, with **Hide Keyboard** always in reach at its end. The text ends above the bar, so no line is behind
  it. A tap on a tool leaves the caret and the keyboard where they are.
- **On the Mac** they are a quiet row of small icons between the tags and the text, with the keys in their tooltips. Tab goes
  from the tags to the text past them, since each has its keys. The keys work on a tablet's hardware keyboard too, and only
  while the text has the caret.
- **A tool that is on looks chosen**, and pressing it takes its marks away. It works on what is selected, each line by itself,
  and the same words stay selected. With only a caret, a mark goes in as a pair around it; at the end of the marked words the
  same tool steps out of them, so ⌘B, a word and ⌘B write one bold word. In a code block only Code works, which removes the block.
- **Return** goes on with a list, a checklist (unchecked) or a quote, and the numbers after a new item count on. On an empty
  item it ends the list with a blank line, without which Markdown would take the next words into the last item.
- What an input method is still composing is never touched.

### Reviewing a note suggestion

Keep the note text visible and editable. Show beside the request whether it runs on the device's own model or on the `cheap` tier. Show the source, title and tag together before acceptance. Preserve the original shared item and keep the note unsaved until explicitly saved.

| Event | Feedback | Motion |
| --- | --- | --- |
| Copy text from a shared draft | Open the standard note editor or explain an existing draft | Standard navigation |
| Request title and tag | Busy button, then inline suggestion or error | Standard busy indicator |
| Edit during generation | Ignore the old result | No transition |
| Accept or dismiss | Update fields only on acceptance, then remove the review | No animation or focus jump |

### Shared Board

Keep the room name above every preview. The publisher and recipient see the same plain text, section labels and checklist states. The footer identifies a read-only version and flags shortened pages. Place update and removal actions on the publisher’s detail screen only. A removed page disappears from an open view and the reason is announced.

| Event | Feedback | Motion |
| --- | --- | --- |
| Open a shared Board or choose a destination | Named header and grouped page lists | Standard navigation |
| Review or open a page | Plain rows and read-only states | No custom transition |
| Publish or withdraw | Confirm the destination, then show the result inline | System dialog and standard busy indicator |
| A page is withdrawn while open | Close the detail and announce removal | No animation or focus jump |

### Mac utility windows

Quick Ask keeps the primary bot’s name and a single focused question field together. Its draft is separate from the main composer. Mac Status and Activity puts the local activity log first, then whether this Mac's tools are offered, and its permissions. The activity log contains status changes and counts, with no message text or error details.

| Interaction | Motion | Reduce Motion |
| --- | --- | --- |
| Invoke Quick Ask or Mac Status and Activity | Focus the existing window or use the system window opening behavior | System behavior |
| Switch status tabs | Standard segmented control feedback, immediate content switch | Immediate |
| Clear the log or submit a question | Immediate update or system window close | Same |

### AI Service

**Settings → AI Service**. Where the administrator provides the models, it says so on top: whose server, which services, and that
there is nothing to set up. Where people may use their own key, **Use My Own Key…** follows, with what that changes: you pay the
provider, and it doesn't count toward your budget here.

With none connected it opens on **Choose an AI service**: one sentence on what a service does and that you pay it for what you use,
then the model providers, each with what it is good for, one marked **Recommended**. A note says that a ChatGPT subscription
doesn't cover this. Someone who may not add one reads **Your administrator hasn't connected an AI service yet**.

**Connecting a service** is one page of three numbered steps: make an account (**Open Website**), copy a key (**Open Keys**,
the provider's own page for keys), and paste it into the native secure field, then **Check and Save**. The page keeps its place
while you are away from the app. Below, **What's a Key?** in three sentences. Check and Save authenticates, sends the key to
your space on the server, where it stays, and tries it with a small request. A key that fails isn't kept, and says why under the field, and what to do ("OpenRouter didn't
accept this key. Copy it again and paste the whole thing.").

A saved key has its own page with **Replace…** and **Remove…**, so nothing destructive sits in a list. Replace shows the three steps again, with **Keep the Key There Is** below them.

Until a service is connected, a bot's empty Thread offers **Connect an AI Service** in place of things to ask.

| Interaction | Motion | Reduce Motion |
| --- | --- | --- |
| A step is finished | its number crossfades to a check, `fast` | changes at once |
| Check and Save | spinner in the button until the provider answers | static spinner icon |

### Answer Quality

**Settings → Answer Quality** offers a result, not a model: **Best Answers**, **Balanced** (the default) or **Lowest Cost**, as rows with a
check and a sentence each. One choice sets every chat tier
([Presets](architecture/runtime.md#presets)). It saves at once and applies from the next message. **Choose Models Myself** opens
[Models](#model-tiers) in Advanced; after a choice there, this page says **Custom** until you pick a preset.

### What Bots Can Do

**Settings → What Bots Can Do** has two groups: **On Your Devices** (calendar, reminders, location, music, Health, and with a Mac
Shortcuts, Messages and Local Shell), and **Online and at Home** (web search, then the connected MCP servers by name, and
**Connect Something Else**, which adds an MCP server). Each row has the tool's name, a plain sentence on what it lets a bot do, and
On or Off; a tool that always asks says so in that sentence. A tool of a device says which has it (**On Sam's iPhone**), and when that one was last there if it isn't now.

A tool's page is the same for each: its switch (**Let Bots Use Reminders**), **Before Changing Anything** where there is a
choice, **Use This Device** where more than one has the tool, **Share for Routines** for calendar, reminders and location (off at first, with what is kept on the server and until when), and **Try It**, two things to ask. Choosing one opens the Thread with it written in the composer; nothing is sent until
you send it.

### Spending

**Settings → Spending** leads with the month's amount in large type against the budget (`Progress`, `warning` from 80%, `destructive` at the limit) and today's beside it, then each bot's share. At the limit it says what happens now and when the month starts again. **Ask for More…** takes an amount and a note, and shows the administrator's answer. What an own key cost stands apart.
**Your Own Limits**, below the budget, has **Daily Limit for Routines** and **Limit for Each Routine**, with a note that limits pause routines and never stop your own
messages. **See Your <service> Bill** opens the provider's billing page, one row per own key; its note says that
Divergent doesn't charge you, and that the provider's bill has the final word. There are no tokens or model names here: cost by
model is in **Advanced → Models**.

- **Daily Limit for Routines** is a switch, then amounts to choose from ($1, $2, $5, **Other Amount…**), $2 at first. **When It's Reached** says
  that you can keep chatting, which still costs money, that routines are skipped until the next day, and that something already under way
  finishes, so a day can end slightly over.
- **At the daily limit**, a notice leads the page: what was reached, that routines are skipped until tomorrow, and **Change Limit**. The same
  line shows at the top of Settings, and the Thread's notice card opens this page. It leaves at midnight, or when the
  limit is raised.
- **Limit for Each Routine** lists the routines with what each used of its limit this month. A paused one leads, with
  **Raise Limit and Resume**, which asks for the new amount and starts it again. It stays paused until then.

The rules behind the limits are in [Cost controls](architecture/runtime.md#cost-controls).

### Voice

**Settings → Voice** (iPhone) works before anything is changed:

- **Talk to Jarvis** (the primary bot's name) starts Talk.
- **How You Talk**: **Take Turns** (the default) or **Live Conversation**, the two modes of
  [Talk](architecture/app.md#voice). Live Conversation says on its row that your voice goes to OpenAI, which charges for it;
  without an OpenAI key it is badged **Needs OpenAI**.
- **The first time Live Conversation is chosen**, a sheet says who hears you, that it costs extra and that it ends after two quiet
  minutes, with **Connect OpenAI** (or **Turn On** when there is a key) and **Not Now**, which leaves Take Turns. Connecting
  returns here with Live Conversation on.
- **Keep Going When Locked** shows only with Live Conversation. It is a setting of its own, off at first, apart from the Live
  Activities switch in Home Screen and Search.
- **Hearing Answers** says which voice reads answers, the iPhone's or OpenAI's.
- When iOS refuses the microphone or speech recognition, a notice takes the place of Talk to Jarvis: that the bot can't hear you, which
  switch to turn on, and **Open iPhone Settings**. The app checks again when it returns to the foreground.

| Interaction | Motion | Reduce Motion |
| --- | --- | --- |
| Choose how you talk | the check moves at once; Keep Going When Locked comes or goes with the layout eased, `base` | instant |
| The microphone is refused or allowed again | the notice and the row swap in place | same |

### Devices

**Settings → Devices** lists the person's devices, this one first: name, icon, **Connected** or when it was last seen, and which tools it
lends. **Add a Device…** shows the code. A device's page has its name, what bots may use on it, and **Remove…**. Then **Recovery Code**
(whether it is saved, **New Recovery Code…**), **Clear This Device's Copy**, **Lock Now**, and apart at the end **Leave This Server…**
(`danger`) ([Devices](architecture/devices.md)).

### Privacy

**Settings → Privacy** says who can see what as the table people read when they joined, in the same words
([Trust](architecture/trust.md#who-can-see-what)), then what the administrator changed for you, newest first. It has no switches: what can
be changed links to where it is.

### Administration

**Settings → Administration** (the administrator's devices) is about the server, never about what anyone does with it. It leads with how the
server stands: its name, **All Good** or what needs attention with the button that fixes it (a failed backup, sleep not
prevented, the disk nearly full, an update waiting), and the month's cost for everyone.

- **People**: one row each with an initial, the month's cost as a thin bar against the limit, and a word where something needs care
  (**Locked**, **Asks for $5 more**, **Suspended**). **Invite…** is the page's one primary button. A person's page has **Limits**, **Models**,
  **Tools** and **Storage**, each row showing **Server default** or the override, with **Use Server Default** to go back; then devices by count
  and last seen; then **Suspend**, **Reset Devices…** and **Remove…** apart. A note says that you can't see their conversations.
- **Defaults for Everyone**: the same four pages, which the rows above refer to.
- **Models and Keys**: shared keys, the models allowed (switches grouped by provider, with prices), each tier's default, the economy model,
  and whether people may use their own key.
- **Budget**: the monthly and daily limit, and **When It's Used Up**: **Switch to a Cheaper Model** with the allowance, or **Stop**.
- **Services at Home**: the addresses opened, and for whom. It says why the rest is closed to others.
- **Backups**, **Relay**, **Updates**, **Name and Machine** (sleep, disk, **Move Server…**) and **Log**.

A request for more is a notification and a line on top of People: the person, the amount, their note, and **Raise This Month**, **Raise Every
Month** and **Not Now**.

| Interaction | Motion | Reduce Motion |
| --- | --- | --- |
| A limit or a switch changes | It shows at once and the row's words follow when the server has it | Same |
| An override is made or removed | The row's value crossfades, `fast` | At once |
| A person joins | Their row takes the invitation's place in the list | Same |

### Advanced

**Settings → Advanced** says that everything works without changing anything here. Its rows keep their technical names, which
match the guide and what others write, with plain outline icons rather than colored tiles:

- **Models** ([Model tiers](#model-tiers), and what each model cost this month), **Keys** (where own keys are allowed), **MCP Servers**,
  **SSH Hosts** (where allowed), **Webhooks** (where available), **Skills** and **Always Allowed** (the grants made with **Always
  Allow This for …** on an approval card, per bot and per tool, each revocable).
- **Weather** (Open-Meteo or Apple Weather, where a device has it), **Where To-Dos Live** (the [Tasks
  provider](architecture/routines.md#tasks-providers)), **Pause Quiet Routines** (the [Inactivity
  pause](architecture/routines.md#hygiene)), **Running** (Mac) and **Updates** ([Updates](#updates)).

**Webhooks** has **Enable Webhooks**, which authenticates. Then it shows the address with **Copy Address**, the new signing key with
**Copy Key** until the page closes, and **Disable Webhooks and Delete Key…**. The key is copied marked as a secret.

**Keys** has **Model Keys** (OpenAI, OpenRouter, DeepSeek) and **Service Keys** (Brave for web search, Amap for its built-in MCP
server): each key's state and what it unlocks, and which are provided by the administrator. A saved one opens its page; Add… opens a native secure field under the row, which
sends the key to the space after device authentication. Where keys stay is the groups' note.

**Running** (Mac) has the **Keep Running** and **Open at Login** switches (Open at Login is dimmed while Keep Running is on, which
already starts the app at login; turning Keep Running on first confirms that the app restarts), with a note that they keep this Mac's
tools available and that bots run on the server either way; then **Mac Status and Activity** with Open….

### Location

**Settings → What Bots Can Do** has a **Location** row that shows what the system allows and never asks: **Ask** (the first request about where you are brings up the system's question), **Allowed**, **Off** or **Unavailable**. Off says that the assistant asks which city instead, with **Open Settings** on phones and tablets and the path in System Settings on the Mac. There is no place or coordinate to type. The row is read again when the app comes back, and its value changes in place, with Reduce Motion too.

### Model tiers

**Settings → Advanced → Models** has one row per chat tier (Fast, Smart, Cheap, Classifier) with what it does
and its model, which pushes the tier's page (on the Mac it takes the category's place in the Settings window, with
Back). The page opens with **Default**, the model the tier uses with no choice saved, then the keyed providers in a
segmented control (only with more than one key), a search field, and the setups the
[catalog](architecture/runtime.md#the-model-catalog) offers the tier from the chosen provider, in its order. Each row
shows the model's name, then its maker on OpenRouter, context, price in and out per million tokens, its thinking
level (unless off, as for a System One model, whose price out is $0) and the OpenRouter providers it is limited to ("via …"). The chosen row has iOS Settings' check
mark and is selected for screen readers. A choice saves at once, as in iOS Settings' list pickers, and the page stays
open. Search matches every word against name, id, maker and providers, within the shown provider only; changing the
provider clears it. With no match, **No matching models**. A saved model the tier no longer offers heads its
provider's list, checked, saying so. Models the administrator doesn't allow aren't listed. Without a model key, the page says to connect a service in AI Service, or that the administrator has to. Below the tiers, each
model used this month with its tokens and cost.

| Interaction | Motion | Reduce Motion |
| --- | --- | --- |
| Open a tier's page or go back | phones: the system's push and pop; Mac: the page swaps in place | the system's / same |
| Choose a provider | the segment's fill springs over (`spring.snappy`); the list swaps at once | the fill jumps |
| Type a search | the list narrows at once; **No matching models** rises in (`base`, 8pt) | appears |
| Choose a model or Default | the check mark moves at once; a selection haptic on phones | same, with the haptic |

### Saved facts

A bot's **Memory** page has its facts and Add Fact under its name. Show the retention choice or last applicable date on each fact. Use a native push for the editor, the existing segmented control for retention and an inline date field only for temporary facts. The person’s day governs expiry.

Keep drafts visible on validation errors, a lost connection or a conflicting edit. Show a changed value alongside the draft and let the person load it explicitly. Confirm removal and explain what happens to the original conversation. Changes to status and errors appear immediately with no additional motion.

### Updates

**Settings → Advanced → Updates** (every device; on the Mac also **Check for Updates…** in the app menu) shows the version that runs,
then one row for where an update stands, with **Check for Updates**, or **Restart** on the Mac once one is ready. A phone
or tablet can't restart an app, so the row says it starts the next time Divergent opens. On the Mac a toast says once that
an update is ready, with **Restart**. Restarting stops nothing on the server. A check nobody asked for fails
silently. On the welcome screen nothing is said, since a toast would cover its buttons. A new Android app has **Install** in the row and in a toast, which opens the system's installer; when Android isn't allowed to install it, a toast says where to allow it.

| Interaction | Motion | Reduce Motion |
| --- | --- | --- |
| Check, download, ready or failed | The row's words and icon change in place; the button shows its spinner while busy | Same, static spinner icon |
| An update is ready (Mac), or a new app is (Android) | The standard toast | Appears / disappears |

### Vault

**Settings → Vault** leads with its size and one sentence: your notes, facts and files, encrypted on the server. **Export My Data…**
(which authenticates) says that the copy isn't encrypted. On a Mac **Keep a Folder on This Mac** is a switch; on, it shows the path with
**Show in Finder** and **Move Folder…**, whether it is in step, and a warning when the folder is in iCloud Drive or another synced folder.
**Rebuild Index** is a plain button that shows progress in place; the vault stays usable meanwhile.

Below, files the vault layer couldn't read, and assets nothing links to, each with its path and **Delete…**, and **Recently Deleted** with
**Put Back**. A **Datasets** group lists each dataset (title, size, row count; a mismatch with its declaration in `warning`), each with **Export
Copy…** and **Replace from File…** (which authenticates), then the collectors as switches; turning one on authenticates and says in the
group note what it collects and from which device.

The vault conflict card follows the card rules ([App](architecture/app.md#cards)). Status, progress and the index count update in place without extra motion, including
with Reduce Motion.
