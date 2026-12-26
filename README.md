# Divergent

A personal assistant in the spirit of Jarvis: one long conversation with a bot that answers quick things
itself, hands bigger work to workers that return typed results, asks before risky actions, and wakes up on its own
for reminders, briefs, and watches. Built on [Pi Durable](https://github.com/earendil-works/pi).

- Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- UI design: [docs/DESIGN.md](docs/DESIGN.md)

## Get Started

On first run the Thread shows **Set Up Jarvis**: choose a model provider, paste its key into the secure field and choose
**Start Jarvis**. On the Mac, also choose where your [vault](#your-vault) goes. The key goes straight to this device's Keychain (on Android, its Keystore). Add or remove keys later in **Settings → AI Service**.

Someone may have sent you a setup link or QR code instead: choose **Use a Setup Link**, or just open the link or scan the code ([Set up someone else](#set-up-someone-else)). To use the bots on your Mac from this device, choose **Connect to a Mac** ([Use your Mac's bots on your phone](#use-your-macs-bots-on-your-phone)).

### Find your way around

On iPhone the app opens in the Thread of the bot you used last (your primary bot, the first time). Go back, or swipe right, for the list of your **bots**: each with the last thing said, when, and a dot when something new came, then your rooms. Tap one to open its Thread. A number beside Back says how many bots have something new. **Settings** is at the top left of the list, **+** makes a bot or a room, and **Search** at the bottom looks through every bot's Thread at once.

Tap the name at the top of a Thread for the bot's page. It holds everything of that bot's: its [**Library**](#library), **Board**, **Tasks** and **Notes**, then its **Routines**, persona and memory. Swiping right always takes you back to where you came from. The search button (top right) searches the Thread you are in.

To keep a bot at the top of the list, press and hold it and choose **Pin to Top**, or tap the pin on its page.

On the Mac, the sidebar has your bots beside the Thread, and under them the places of the one shown; the menu bar's **Go** menu reaches the places with ⌘1–⌘6 and ⌘F, and the **Bot** menu switches bots with ⌃1–⌃9. **Settings…** is ⌘,.

In a long Thread on the Mac, the ticks to the left of the conversation are your messages. Point at one to see what you asked and how the answer starts, click it to go there, or drag along them. ⌥⌘↑ and ⌥⌘↓ go to your previous and next message. The ticks need some margin, so widen the window if you don't see them.

On an iPad in a wide window, the sidebar has your bots, then Search, Board, Tasks, Routines, Notes, Library and up to eight pinned pages of the one shown, and Settings. Tap a title to open the page, then the bot to go back to its Thread. In a narrow window it works as on iPhone.

Settings holds what all the bots on a device share; what belongs to one bot is on its page ([Your bots](#your-bots)). Until you're set up, it starts with a short list of what to do next. Later, anything that needs you shows at the top, with a button that fixes it.

- **AI Service** connects the service that does the thinking, step by step. **Answer Quality** chooses between the best answers and the lowest cost. **What Bots Can Do** turns on your apps, the web and your home. **Spending** shows what it costs and sets limits.
- **Notifications**, **Voice** on iPhone, **While You’re Away**, **Look and Language** (light or dark, and English or Simplified Chinese), **Home Screen and Search** on iPhone and iPad, **Quick Ask and Shortcuts** on the Mac, and **Other Devices**.
- **Advanced** has the technical settings: Models, Keys, MCP Servers, SSH Hosts and Webhooks on the Mac, Skills, Always Allowed, Vault, Backups on the Mac, Weather, Where To-Dos Live, Pause Quiet Routines, Relay and Setup Kits, Running on the Mac, and Updates. Everything works without changing anything there.

Paths in this guide name the category and then the item, such as **Settings → What Bots Can Do → Health**. Search finds a setting by its everyday or its technical name. On the Mac, choose a category on the left to edit it beside the list.

Connectors are added here, never by the assistant. Adding or changing a connector or its policy, a key, webhooks, the local shell or a bot's persona asks for Face ID, Touch ID, your passcode or your Mac account password first. Adding a connector is also its first approval. Each connector’s page (every MCP server, SSH host and group of this device’s tools) says what happens before a bot changes anything: **Go Ahead**, **Ask If Unsure** or **Always Ask Me**. **Ask If Unsure** lets a change go ahead only when it clearly matches what you asked in that conversation; otherwise it asks. This device’s tools start at **Go Ahead**, except those that always ask; MCP servers and SSH hosts start at **Always Ask Me**. **Settings → Advanced → Always Allowed** lists the tools you allowed from an approval card, one grant per bot and tool.

### Ask from the Mac menu bar

Open Divergent’s menu in the menu bar (two rings around a dot) and choose **Quick Ask**. You can also open it from **Settings → Quick Ask and Shortcuts** and enable **⌥⌘J** (Option-Command-J) to ask from any app. The shortcut starts off. If another app has claimed it, the menu and Settings still work.

The window names the selected bot. Return sends, Shift-Return adds a line, and Escape keeps the unsent question in memory for that bot. Switching assistants or quitting clears these drafts. Replies and approvals appear in the Thread. A separate message or edit in the main window stays intact.

Divergent updates itself: it downloads new versions in the background and starts them the next time it opens. **Settings → Advanced → Updates** shows the version and checks at once, and on the Mac offers **Restart**. On iPhone and iPad, larger updates come through TestFlight or the App Store. On Android, choose **Install** for a larger one; the first time, Android asks you to let Divergent install apps.

To keep the assistant up on the Mac, turn on **Keep Running** in **Settings → Advanced → Running**. Divergent restarts once, then starts at login and again after a crash; choosing **Quit** still stops it. **Open at Login** only opens it when you log in, and is dimmed while Keep Running is on.

**Mac Status and Activity** shows running tasks, pending approvals, enabled routines and today’s estimated spend. Its activity log keeps up to 60 status changes in memory. Select **Permissions** for local tools.

### Read a live answer

Type a follow-up while the assistant works. **Stop** ends the current run and keeps the draft. **Send** submits the draft. Open an answer’s steps to read them while the next answer grows. Choose **Jump to Latest** (the down arrow above the composer) to resume following the conversation. Every answer has **Read Aloud** and **Copy**.

### Refer back to an answer

Select part of an answer (hold your finger on it, or drag with the mouse and right-click) and choose **Cite**. The passage lands in your message where the caret is; keep typing around it, and cite as many as ten. **Copy** in the same menu copies plain text, and **Copy as Markdown** keeps the formatting and links.

Press a citation to read it in context, add a comment, or remove it from your message. **Go to Message** takes you to the passage in the conversation, also from messages you have already sent.

### Use a dedicated Mac workspace

Local shell is optional and starts off. It needs a **separate standard macOS account** with no administrator privileges, personal files or personal credentials. Use an account reserved for this purpose. Leave this feature off if you don’t have one.

1. In the Mac app, open **Settings → What Bots Can Do → Local Shell** and choose **Set Up Local Shell**. Enter the dedicated account’s short name.
2. The Mac ZIP includes a separate executable named `divergent-shell`. In the dedicated account, open Terminal in its folder and run the command shown by Settings. Leave it running and switch back to your own account. No password goes into Divergent.
3. Choose **Verify and Enable** and confirm with Touch ID or your password. The shell tools are available on the next request. Put work files in the dedicated account’s **Divergent** home folder.
4. Ask your assistant to inspect a file or run a test. Review the exact account and action on the Mac. Every operation asks, including a read. Approving shares the result with the model provider.
5. **Disable Local Shell** blocks subsequent app requests immediately. Stop the helper in the dedicated account with Control-C. A command already dispatched may continue.

For code changes, put a trusted Git repository in a subfolder such as `Divergent/projects/Atlas`. Ask “In a new worktree for projects/Atlas, update the README and show me the diff.” The coder asks before creating a separate checkout of the latest local commit. Uncommitted files stay in the original folder. The two checkouts share Git history. The assistant reports the new `worktree-…` folder so you can review and keep or discard changes yourself. Git must be installed on the Mac.

Bash starts in the workspace with a clean environment. The account’s operating system permissions determine which files and network resources it can use. The workspace is the starting folder, not a sandbox. Other software running as the Mac app’s user can also talk to the helper. The helper accepts only that user over a local Unix socket. Do not run it on a Mac where that login is untrusted.

### Find a message

On iPhone or in a narrow iPad window, choose the magnifying glass at the top right of the Thread. To search all your bots at once, choose **Search** at the bottom of the list of bots. On the Mac or in a wide iPad window, choose **Search** in the sidebar. Type a word or phrase to search this bot’s messages, file names and card text. The newest matches appear first. Choose **Search Older Messages** to keep looking further back.

Open a match to read it in context. **Earlier Messages** and **Later Messages** extend the conversation in either direction. Use the magnifying glass again to return to the match. Back returns to your search, and **Back to Thread** returns to the live conversation with your draft intact.

Search is read-only. It does not call a model or open attachments. It works offline. Unsent messages, private tool arguments and worker logs stay out of results.

### Reusable instructions and Board templates

In **Settings → Advanced → Skills**, find **New Skill**. Give it a short name such as `ferry-check`, describe when to use it and write the steps in Markdown. Choose **Save Skill**. Every bot can see the name and description and load the instructions when needed. Keep passwords and keys out of all three fields. Your model provider may receive this text.

You can also ask in the Thread to save a procedure. Read the proposed instructions before approving. **Deny** leaves the library unchanged. Saving a skill grants no permissions.

To reuse a Board page, open **More → Save as Template** on a trusted native page. Check the contents first. The template includes current data, even checked items, and page actions. Automatic refresh schedules stay with the original. Open the template in **Settings → Advanced → Skills**, give the copy a title and choose **Create Board Page**. Deleting the skill leaves existing pages intact. **Copy SKILL.md** copies only the procedure and its description.

Back keeps unfinished edits in memory for this session. If the saved skill changes elsewhere, use **Copy Draft** before choosing **Discard Edits** and reopening it.

### Your vault

Your facts, notes, skills and the files you attach are plain files in a folder on this device, the **vault**. On the Mac you choose the folder during setup (by default **Divergent Vault** in Divergent's own folder, in your Library); **Settings → Advanced → Vault → Show in Finder** opens it. Tools that uninstall an app with its files delete that folder too. On iPhone and iPad it is in the Files app under **On My iPhone → Divergent** (**On My iPad** on iPad). Each bot has its own folder; `data/` holds tables the bots share.

Open and edit the files in any app. Divergent notices and uses your changes to notes, facts and skills. Keep passwords and keys out of the vault: a file that contains one is withheld from the assistant until you remove it.

If a file changes while Divergent is also saving it, nothing is overwritten. Divergent saves its version beside yours as `<name> (conflict <date>).md` and points to both in the Thread. Compare them and keep what you want.

Each device has its own vault, and Divergent never syncs it. Keep the vault out of iCloud Drive and other synced folders; the Mac warns you if it is in one. If search seems out of date, choose **Settings → Advanced → Vault → Rebuild Index**. Removing a bot moves its folder to the Trash ([Separate bots](#your-bots)).

Tables of your data are **datasets**: SQLite files, each described by a Markdown file. They are kept in the app's private storage rather than your vault folder, so other apps can't read them. To open one in another tool, choose **Settings → Advanced → Vault → Datasets → Export Copy…**; **Replace from File…** brings an edited copy back. Ask the assistant to log something ("log ¥80 for lunch") and it adds a row. To bring in a spreadsheet, drop a CSV, JSON or SQLite file into the vault's `Import` folder or share it to Divergent, then confirm the columns the assistant proposes. Under **Settings → Advanced → Vault → Datasets** you can turn on collectors that copy your Health, Calendar or assistant activity into datasets every day. They start off. On iPhone and iPad, deleting the app deletes your datasets, so export any you want to keep first.

### Library

A bot's **Library** gathers what was shared in its conversation: the photos and documents you attached, and every link either of you mentioned, the latest first. Open it from the bot's page on iPhone, or from the sidebar on the Mac and iPad (⌘6). Show only **Media**, **Links** or **Files**, or search them all. Tap the star beside something to find it again under **Starred**.

A link opens in your browser. Press and hold it (or right-click) and choose **Show in Thread** to see where it came up, or **Copy Link**. Links show the first letter of their website rather than its icon, so opening the Library contacts none of those sites.

### Notes and connections

Open **Notes** from the bot's page (or the sidebar on the Mac and iPad, ⌘5) and search titles, text or tags. A note opens with its Markdown formatted: headings, lists, tables, links and code. Choose **Edit Note** to change it, **Read Note** to see your edit formatted, and **Save Note** to keep it, or start one with **New Note**. The notes of a paired Mac's bots open on your other devices too; edit them on the Mac. Back keeps unsaved edits in memory, each with its bot, until you quit. If the assistant changes your note meanwhile, copy your edits before reopening it.

On iPhone, **Review Draft → Copy to a New Note** brings shared text or a Shortcuts question into the editor. This keeps the original in the inbox. You can also start from a blank note. Choose **Suggest Title and Tag** to see a proposed title and category. Review the source and choose **Use Suggestion** or **Dismiss**. Only **Save Note** writes the note to your assistant.

**Settings → Answer Quality** is the easy way to choose: **Best Answers**, **Balanced** or **Lowest Cost**. To choose a tier's model yourself, open **Settings → Advanced → Models** and choose the tier. **Default** follows the keys you have. Below it, pick a provider when you have more than one key, then a model, or search by name, maker or provider. Each tier has its own short list, chosen for Divergent and kept current with each release; under each model's name you see how much it thinks and, on OpenRouter, which providers serve it. A model you chose keeps working after it leaves the list.

These suggestions and summaries of long answer notifications use the `local` model tier: the device’s on-device model where available (Apple Foundation Models on the Mac, and on an iPhone or iPad with Apple Intelligence). Otherwise they use the `cheap` tier, which sends the text to that tier’s provider. The full answer stays in the Thread. Model tiers are in **Settings → Advanced → Models**.

Use **Share Markdown Copy…** on iPhone or **Save Markdown Copy…** on Mac to share a note’s current title, tags and text, including your unsaved edits. The copy is unencrypted. Choose a private destination if the text is sensitive.

SSH runs on the Mac only. Under **Settings → Advanced → SSH Hosts**, add the alias or address, optional user and port. You can paste `sam@studio.local:2222` or `sam@[2001:db8::1]:2222` in **Host** and tap **Split into SSH Fields**. Review the values, tap **Save** and authenticate. Use brackets around IPv6 addresses when including a port. The Mac uses the system SSH client and already trusted hosts. A host’s policy starts at **Always Ask Me**. Choose **Read Only** only if the remote account already restricts writes; commands then run without asking.

Reopen the saved host and tap **Test Connection** to check the login. The Mac runs a fixed `printf` command and checks the reply. This creates no background job. Tap **Done** to close the editor. If the host key is unknown or has changed, verify the fingerprint with the server owner before updating `known_hosts` on the Mac. If sign-in fails, check the saved user and which SSH key that account accepts.

For remote coding, use a dedicated account on a trusted Unix host. Put a project such as `Atlas` under `~/Divergent` on that host. Install Python 3.8 or later, Bash and Git there. Ask “On studio, make a worktree for Atlas and run its tests.” Check the host and destination on each approval. Worktrees, edits and workspace Bash require a writable host. The workspace tools (files, worktrees and Bash) work only in a request you start; routines, webhook events and other bots can’t use them. The file tools handle regular UTF-8 files up to 16 KiB. Bash has the remote account’s full access. The SSH job directory stores commands and output, so keep secrets out of requests.

Under **Settings → Advanced → MCP Servers**, enter a Streamable HTTP endpoint. Paste the server's token into the secure **Authorization** field. A bare token is sent as `Bearer <token>`; include a scheme yourself (`Token …`) if the server wants another. The token is saved in this device's Keychain and never shown again; to change the URL, enter it again. For the built-in services you can instead reference the assistant's key, such as `Bearer pi-host-key:amap`, which the host only sends to that service's own addresses. Keep credentials out of addresses and descriptions. **Settings → What Bots Can Do** controls which tools this device offers. Adding, changing or removing a server applies on the next call.

When a server is unreachable after the app starts, **MCP Servers** shows its saved tool count and an **Offline** badge. Select **Reconnect Unavailable Servers** to try discovery again. Saved tools stay unavailable until the server confirms its current list.

To run an MCP server on the Mac, open **Settings → Advanced → MCP Servers**, choose **Add MCP Server** and then **Local Program**. Enter the absolute path to the executable and one literal argument per line. Keep secrets out of arguments. Set key references on the Mac as `NAME=pi-host-key:service`. Review the path, arguments and key access before saving and authenticating. Approved servers run with your Mac account’s permissions. Remove a server to withdraw that permission.

Under **Settings → What Bots Can Do → Shortcuts** on the Mac, allow individual Shortcuts. The change applies on the next call. Each run asks for approval and returns plain text. Music on Mac needs permission to automate Music. An album or artist query plays one matching track.

Under an answer, tap its step count to see each action in order. Repeated steps and failures stay visible. Tap again to collapse the list.

After a successful Music request in a Thread, a card records the playback action and any available song, artist and playlist. Search for the artist or track to revisit it. Opening the result won’t play anything.

Messages starts off. Enable it on the Mac under **Settings → What Bots Can Do → Messages**; it applies on the next request. Searching requires Full Disk Access and looks at up to 20,000 recent messages. Sending requires Automation access and a separate approval for the exact recipient and text. It works only with existing one-to-one chats.

**Settings → Advanced → Backups** on the Mac offers encrypted nightly backups. Save the recovery code when it appears and keep it separate from the files. Backups include your vault, conversation history and settings. They exclude keys and MCP server tokens, which stay in the Keychain, and the vault’s search index, which is rebuilt. To recover on another Mac, choose the backup file, enter the code, choose a folder for the restored vault, authenticate and restart Divergent. Restore keeps a copy of the previous store. It clears Always Allowed grants and ends While You’re Away, sets every SSH host to **Always Ask Me**, disables MCP servers, and disables webhooks and deletes their signing key; enable webhooks again for a new key. Add your keys again on a new Mac and review MCP servers and SSH policies after recovery.

Backups are on the Mac only.

### Attach a document or photo

Tap **+** beside the composer and choose **Photo** or **Document** (with a model that can't see images, + opens documents at once), or drag a file onto the Mac composer. A message holds up to four, and needs no words of its own. Tap the attachment to preview it. You can remove it before sending or while editing a waiting message. Your assistant and its model provider can see the attached content when you send.

- **PDF** — Choose a PDF up to 8 MiB, 100 pages and 512 KiB of extracted text. Select the pages to include and choose **Attach Text**. Each selection can contain up to 32 KiB, including the page numbers. The original PDF and omitted pages stay on the device. Review the extracted text for hidden content and recognition mistakes. For documents without selectable text, the app tries on-device recognition on up to ten textless pages. It skips unreadable pages and shows which ones were skipped. Password-protected and copy-restricted PDFs are unavailable.
- **Word, Excel and PowerPoint** — Choose a DOCX, XLSX or PPTX file up to 8 MiB. Select Word sections, Excel sheets or slides and tap **Attach Text**. Long sections are split into smaller parts. Expand long previews to check the full text before sending. Only the file name, selected labels and text are shared, up to 32 KiB in total for the labels and text. Review for private or off-page content. Excel shows saved values, so dates can appear as numbers and formula results may be stale. The reader accepts up to 100 parts and 512 KiB of text. For encrypted, macro-enabled, older or very complex documents, export a smaller plain copy or PDF.
- **Text** — Attach one UTF-8 document up to 32 KiB. Supported extensions include TXT, Markdown, CSV, TSV, JSON, XML, YAML and LOG.
- **Photo** — With an image-capable conversation model, pick or paste a JPEG or PNG up to 1 MiB after resizing.

### Choose where to keep to-dos

Open **Settings → Advanced → Where To-Dos Live** on the device. Each device chooses its own. Keep **Reminders** enabled in this device’s tools, such as **Settings → What Bots Can Do → Reminders**. Apple Reminders is the default.

- **Google Tasks** requires your own OAuth client and refresh token. Leave the list ID empty to use your default list. Due dates have no time of day.
- **CalDAV** needs the HTTPS address of a calendar that supports to-dos, its account name and app password. Choose a display name you’ll recognize when reviewing changes.

Divergent verifies the new account before saving it in Keychain. Switching back to Apple Reminders removes the saved connection. Your existing items stay with their original provider. See [setup and limits](docs/architecture/routines.md#tasks-providers) for account requirements.

After connecting Google Tasks or CalDAV, tap **Preview List** to check the count and up to three open titles. Tap **Refresh Preview** to reread the list or **Hide Preview** to clear it. The preview opens only on request. The device must trust the CalDAV server’s HTTPS certificate.

If someone edits a to-do while you’re reviewing a completion, ask the assistant to list it again. Entries without a usable revision can be read here and completed in their original app.

For an alert at a specific time, ask for a timed reminder. To see work the assistant has delegated, open **Tasks**. Select **Details** to read a result or **Review in Thread** to respond to a request.

### Edit a Calendar event

Turn on **Calendar** in this device’s tools, such as **Settings → What Bots Can Do → Calendar**. Ask the assistant to find an event, then ask for a change, such as “Move my museum visit to Friday at 2 pm for 45 minutes.” Check the calendar, current title and time, and the proposed changes before choosing **Allow**. **Deny** leaves the event alone.

You can rename an event, change its dates or times, or replace or clear its location or notes. Edits always ask. If the event has changed since it was listed, ask the assistant to find it again. Recurring events, detached occurrences, events with attendees and read-only calendars are excluded.

### iPhone and iPad fitness and sleep

In the packaged iPhone or iPad app, turn on **Settings → What Bots Can Do → Health**. Ask for one metric at a time for up to 31 days. For example, “How far did I walk or run each day last week?”

Review the metric and dates before approving. Keep Divergent open for the first request so iOS can ask for access to that metric. Daily values go to the assistant and its model provider and may remain in conversation history. Divergent cannot write to Apple Health. A missing reading means there was no readable data. [Apple keeps read permission private](https://developer.apple.com/documentation/healthkit/protecting-user-privacy), so a missing reading can also mean access was declined.

Turn off **Health** in Divergent to stop new requests. Manage individual permissions in **Health → your profile → Apps → Divergent**.

### iPhone and iPad photo search

In the packaged app, enable **Settings → What Bots Can Do → Photos** and tap **Open Photo Search**. Keep the app open on Wi-Fi while it downloads [Apple’s MobileCLIP-S2 encoders](https://huggingface.co/apple/coreml-mobileclip) and a tokenizer from Hugging Face (about 200 MiB). Choose specific photos or allow library access. You can change the selection later.

Try a short description like “a blue car”. The device ranks nearby visual matches, so a result may appear even if there is no exact match. You can open each preview on the device. Hidden photos are excluded and the indexer uses only images available locally.

Local searches stay on the device. Your assistant can also search from the Thread. Each request asks before sending ranked dates and search coverage to the model provider. Photos and their identifiers stay on the device.

Turning off **Photos** removes the index. Use **Manage Model** to delete the download too. Manage the system permission separately in the system Settings app under **Apps → Divergent → Photos**.

### iPhone and iPad alarms

Enable **Settings → What Bots Can Do → Alarms**. Keep Divergent open for the first permission prompt. If access is off, open the system Settings app and choose **Apps → Divergent → Alarms**. You can ask for a one-time alarm up to a year ahead. Setting or canceling one requires approval. Listing and canceling cover only alarms scheduled through Divergent. Turning access off blocks new requests and leaves existing alarms in place.

### Interactive Board pages

Ask your assistant to add a control, for example “Show my open Garden reminders on the Board and let me check them off.” Review the action and argument template when adding it. A reminder check waits for the service to confirm completion. A newer version of the list replaces that local confirmation.

On a Board page, you can approve or deny the tapped action without leaving the page. A button for an MCP tool asks every time and shows the server, tool and values to send. If the connection changes while you review it, open the current page and try again. The button reports completion. To display data from a service, ask for a read-only refresh.

Ask for a canvas or an interactive page ("make me an interactive page that shows how compound interest works") when a list or chart isn't enough, and ask for changes the same way. Open an artifact from the Board or Thread to use its interactive page. **Show Card** returns to the native view. What you save in a page is kept at once, in that page only: a page can't act anywhere else. Archived and offline pages are read-only. Only the current version of a page is kept, so ask your assistant if you want something changed back.

Some MCP tools include an app with their result. Open it from the Thread or Board. If the original server is connected, the app can ask to run another tool on that server. When several requests arrive together, the panel shows how many are waiting. Review them one at a time. Check the server, tool and arguments in each request. Choose **Deny** or **Allow Once** and confirm an approval on your device. The app receives the result. The saved copy stays unchanged.

An MCP app can also suggest a message for your assistant. Review the server name and the full text. Choose **Deny** to discard it, or **Send to Thread** and confirm on your device. **View in Thread** opens the conversation with the source shown under the message. If you leave a review open for two minutes, it expires. The app learns whether you sent the message. Your conversation and the assistant’s reply stay private. Sending the message gives the app no permission to perform other actions.

You can still read the original result offline. Apps cannot load external resources or open links. Use **Show Card** if a page requires a live website. Use **More → Delete…** to remove the saved app.

### Share a Board page

To share in Divergent, open a page and choose **More → Share with Bots…**. Select a room. Check the destination, version and visible content, then choose **Share This Copy… → Share Page**. A shortened copy is marked in the preview. Sharing uses text and checklist states. It leaves images, interactive controls, private data fields and page code out of the copy.

Open **Shared Board** from a room, or use the people icon on your Board. The bots can use shared content in subsequent discussions, which can send it to their model providers. Publishing alone starts no discussion.

Changes to your original stay private. Open your shared copy to **Update from Board…** or **Remove Shared Copy…**. Archiving or deleting the original does not remove a published copy. Removal cannot recall earlier discussions, saved copies or backups.

On iPhone, open an artifact and choose **More → Share HTML Copy…**. On Mac, choose **More → Save HTML Copy…**. The file is a read-only snapshot. For an interactive page, it contains the native card and omits the page code. It can include visible text and embedded images, so choose the recipient carefully. Remote images stay offline and buttons cannot run actions. Large copies may be shortened and marked as such.

### Share to the iPhone

The full iOS package includes a Share extension and the **Save a Question in Divergent** action for Shortcuts. Share a selection, link, small UTF-8 document, PDF, Office document or photo, or save a question in Shortcuts. If an app shares a photo with text or a link, use the selector above the preview to choose one attachment. Tap **Add a Note** for your own instructions. Use **Review Pages**, **Review Sections**, **Review Sheets** or **Review Slides** to choose what to include. Save up to 32 KiB of text, including the labels. For scans, use **+** in Divergent's composer. The extension writes a local draft and keeps the shared content separate from your own instructions. Open Divergent, tap **Review Draft**, then send or discard. A saved draft is never delivered automatically. Neither extension holds model keys or runs the assistant.

### Find a Board page in Spotlight

In the packaged iPhone or iPad app, open an active page. Choose **More → Add to Spotlight** and review the title. Only that title and an opaque link are offered to the device’s Search. The page body stays in Divergent. The system decides when and where to show the result.

Use **More → Remove from Spotlight** for one page or **Settings → Home Screen and Search → Remove All from Spotlight** for all titles. Renaming, archiving or deleting a page withdraws the old title. Changing assistants clears the selection. A result may linger in Search while the system updates its index. The app ignores links for titles you no longer share.

### Talk on iPhone

Talk is a hands-free conversation with your primary bot ([Your bots](#your-bots)). It is on the iPhone only; on the Mac and iPad, use dictation in the composer and **Read Aloud** on an answer. Talk on the Mac and iPad is **Later**.

Tap the waveform in the empty composer to start, and tap **End** to finish. By default Talk uses Apple speech recognition on the iPhone: when you finish speaking, your words go to the assistant as a message, and the answer is spoken with **Read Aloud**. Listening stops when you leave the app.

**Settings → Voice** calls this **Take Turns**. For a conversation that flows like a phone call, choose **Live Conversation** there; it needs OpenAI, and Settings walks you through connecting it. You can speak over an answer. OpenAI receives microphone audio and the assistant’s replies. Usage charges apply. The provider key stays in the Keychain; the session uses a short-lived key. After two minutes of inactivity the session closes. Turn on **Keep Going When Locked** to continue while the phone is locked; otherwise the conversation ends when you leave the app.

In both modes your spoken request and the answer appear in the Thread, and the assistant asks for approval as usual. Ordinary dictation always uses Apple speech recognition.

### iPhone and iPad widgets

Widgets show your primary bot. Add Divergent’s **Status** widget to your Home or Lock Screen for running task and approval counts. Add **Board** to the Home Screen and choose **Settings → Home Screen and Search → Choose Artifact** in Divergent. The widget shows the artifact’s widget view if it has one; otherwise the device shares its title, summary, up to three detail lines and any progress, including future changes. Anyone looking at the Home Screen can read them. **Remove from Widget** stops sharing. Tap the title to open the artifact. The widgets are read-only. iOS controls when they refresh.

On iPhone, **Settings → Home Screen and Search → Live Activities** can also show work and approval status on the Lock Screen and Dynamic Island. This starts off. The activity shows counts and an elapsed timer. While exactly one approval is pending, a fresh Status widget or Live Activity can open the matching request for review in the app; it never allows or denies by itself. **Allow** asks for Face ID, Touch ID or your passcode after you review the action. **Deny** needs no authentication. Turn Live Activities off to end the current display. A Live Conversation has its own switch, **Keep Going When Locked** in **Settings → Voice**.

### Your bots

A device starts with one bot, Jarvis, and keeps up to nine. They can all do the same things: every tool, skill, MCP server and SSH host you set up on the device is there for each of them, and they share its provider keys and budget. What each has of its own is its conversation, its persona and its memory, and the Board, notes, tasks, routines and approvals that go with them.

To make a bot, choose **+** (at the top of the list on iPhone and of the sidebar on the Mac), then **New Bot…**. Give it a name, pick a color and a symbol so you recognize it, and say what it's for. Its Thread opens next, ready for your first message.

To switch, choose a bot from the list: one step back from any Thread on iPhone and in a narrow iPad window, in the sidebar on the Mac and in a wide iPad window. What you wrote and didn't send waits in each bot's Thread until you quit. In the sidebar layout you can also stay where you are: click the title of a page and choose another bot, and from Jarvis's Notes you are in Homelab's. On the Mac, ⌃1–⌃9 also switch, in the order you made the bots. When another bot is waiting for your approval, the list says so and a line above the composer names it: tap **Review** to go to it, then Allow or Deny there.

One bot is your **primary bot**: Jarvis, until you choose another. It has a star on its picture and is first in the list, with the others after it by their latest message, and it handles what starts outside the window: Quick Ask, Talk, widgets, Spotlight and the menu bar. To replace it, press and hold another bot (or right-click it) and choose **Make Primary**, or choose **Replace…** on the primary bot's page.

To change a bot, tap its name at the top of its Thread, or choose **About** from the same press-and-hold menu. On the Mac, and on an iPad with room for it, its details open beside the chat, so you can change something and try it right away. **Edit…** changes its name, avatar and what it's for; its **Persona** (how it speaks, and standing rules like “use metric units”), **Memory** and handoffs are on the page.

If a server or a host should stay with some bots, such as your work account with a work bot, open it in **Settings → Advanced**, under **MCP Servers** or **SSH Hosts**, and under **Available To** choose **Chosen Bots**. A change applies on the next call. It cannot recall a command already sent.

To let one bot ask another for help, turn on **Ask and Answer Other Bots** for both. For example, ask Jarvis to have Homelab check free disk space. Open **Asked Homelab** or **Reply from Homelab** to read what was shared. A busy bot declines a handoff until its Thread is free. During a handoff, writes require approval.

To remove a bot, choose **Remove Bot…** on its page and confirm with Face ID, Touch ID or your password. Its routines and tasks end, and it leaves its rooms (a room with one member left closes). Its folder moves from the vault to the Trash: **Recently Deleted** in the Files app on iPhone and iPad, the Finder's Trash on the Mac. Put it back from there if you change your mind about the files, or let the system empty it. A new bot with the same name starts fresh. The primary bot can't be removed, only replaced.

### Use your Mac's bots on your phone

Each bot lives on one device: Jarvis on your iPhone and Jarvis on your Mac are different bots, with their own conversations, memory and routines. Your Mac is the best home for bots that should run on time, because it stays up with **Keep Running**. Pair your iPhone, iPad or Android device to it to use those bots from anywhere.

You need a relay, a small server you run that connects your devices without being able to read what passes through. Enter its address and token in **Settings → Advanced → Relay and Setup Kits** on the Mac.

1. On the Mac, open **Settings → Other Devices → Pair a Device** and confirm with Touch ID or your password. A QR code appears.
2. On the phone, choose **Connect to a Mac** (on the welcome screen, or in **Settings → Other Devices**) and point the camera at the code. You can also paste the code's link.
3. Check that both screens show the same six digits, then choose **Pair** on the Mac and confirm again.

The list on the phone now has the phone's own bots under **On This iPhone**, then **On** your Mac's name with the Mac's bots. Those carry a small display on their picture everywhere, so you can tell the Mac's Jarvis from the phone's. Choose one to talk to it: it runs on the Mac with the Mac's keys and tools, and the phone keeps nothing said there after you leave. You can Allow or Deny its approvals on the phone with Face ID or your passcode, and its notifications reach the phone when you're not looking. Its Library, Board, Tasks, Notes and Routines are on its page as for any bot; its name, persona and memory are changed on the Mac. The top of each Thread says where its bot runs, and the app opens again on the one you used last, the Mac's too. If a bot on the Mac waits for your approval while you talk to one on the phone, a line above the composer says so. When the Mac is asleep or offline, its bots say so and wait; the phone's own bots keep working.

To unpair, choose the device in **Settings → Other Devices** on the Mac and **Unpair…**, or **Unpair from** the Mac on the phone. Once is enough: the other device follows, as soon as the two can reach each other. To pair the same phone again, just scan a new code; it takes the place of the old pairing. Unpair a lost phone from the Mac: it stops working at once and held none of the Mac's data.

### Set up someone else

To give a family member a ready-made start, open **Settings → Advanced → Relay and Setup Kits → Make Setup Kit…**. Check what to include: the model provider and models, Jarvis's persona, bots, skills, routines, tools, a to-do provider and MCP server addresses. To include a model key, choose **Add Key for This Kit…** and paste a key you made for that person, with a spending limit (an OpenRouter key with a credit limit, for example). Your own saved keys are never copied. Choose **Create Link** and confirm.

Send the link, or show the QR code. A kit with a key also has a six-digit PIN: tell it to them separately, for example on a call. The link works once and expires after the days you chose; **Settings → Advanced → Relay and Setup Kits → Setup Kits** lists your open kits and can revoke one.

They open the link or scan the code, enter the PIN, read everything the kit sets up, and choose **Set Up Divergent**. Routines arrive paused and MCP servers off until they turn them on. Everything is theirs to change afterwards, and nothing connects their assistant to yours. If a link says it was already used, someone else opened it: make a new kit and revoke the old key at its provider.

### Rooms

To work with multiple bots, choose **+**, then **New Room…**. Choose a name and two to eight bots. Each member must have **Ask and Answer Other Bots** turned on. Rooms hold your own bots on this device. Rooms are listed under your bots; a handoff item in the Thread opens its room too.

Ask a question to start a discussion. Type `@Homelab` to choose who goes first, or use **Reply** beside a message. A mention overrides the reply target. Without either, the bot that just asked a question goes first. Otherwise every member gets a turn. A mention chooses a speaker. All members may see the discussion.

A bot can pass silently. A discussion ends after a silent round, four rounds or eight turns. **Stop Discussion** keeps subsequent replies out of the room. A task already in progress can still finish in its bot’s Thread. Open that Thread to review an approval, make a decision or stop the task. Turning off a member’s handoffs also stops the discussion.

Messages are saved on this device with the conversation, not in the vault. A draft stays while the app is open.

### Signed webhook routines

On the Mac, open **Settings → Advanced → Webhooks**. Choose an unused port from 1024 to 65535, press **Enable Webhooks** and authenticate. Save the signing key when shown. The listener binds to `127.0.0.1` only. It starts again with the assistant. **Disable Webhooks and Delete Key** stops the listener. Enable it again for a new key.

Ask the assistant to create an event routine, for example “When a ci event has status failed, notify me that the build failed.” The event source goes in the URL. A filter compares top-level fields with text values. Payloads are untrusted and follow routine budgets and approvals. A webhook can reach only matching routines on this Mac.

Send a UTF-8 JSON body up to 64 KiB. Set `X-Delivery-ID` to a unique value and reuse it with the identical body for retries. Sign the event source, a line feed, the delivery ID, a line feed and the exact body bytes with HMAC-SHA256. Use the key as displayed, without hex decoding it. The following Node example expects the key in the sender’s `HOOK_SECRET` environment variable.

```js
import { createHmac, randomUUID } from "node:crypto";

const source = "ci";
const id = randomUUID();
const body = JSON.stringify({ status: "failed" });
const signature = createHmac("sha256", process.env.HOOK_SECRET)
    .update(source + "\n" + id + "\n" + body).digest("hex");
const response = await fetch("http://127.0.0.1:8790/hooks/" + source, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Delivery-ID": id, "X-Signature": "sha256=" + signature },
    body,
});
console.log(response.status, await response.json());
```

Sources use 1–64 letters, digits, underscores or hyphens. IDs allow those characters and dots, up to 128 characters. The assistant remembers the last 512 deliveries across restarts. Reusing a source and ID with a different body returns HTTP 409. A successful reply lists the routine IDs that accepted the event; an empty list means no routine matched. A busy routine queues the event and runs it when free; more events for it arriving meanwhile are coalesced into that one queued run.

### Edit Routines

In **Routines**, choose **Edit** to change the name, reminder text or instructions. For a single regular schedule you can change the time or interval. The days and time zone stay the same. Paused routines stay paused. The iPhone and iPad schedule the first 48 reminder alerts due within seven days, including repeats, so they can fire while the app is suspended. Opening the app refreshes the schedule. Other routines on iPhone and iPad run while the app runs: in the foreground, briefly after you leave it, and when iOS grants a background refresh. An Android device schedules the same reminder alerts with the system, so they come on time even when the app is closed. Other routines run while the app runs, and what came due while it was closed catches up when you open it. A Mac with **Keep Running** runs them on time. If you don’t write to a bot for seven days, its routines other than reminders pause; change the number of days in **Settings → Advanced → Pause Quiet Routines**. A routine that reaches its monthly limit pauses too, and stays paused until you resume it in **Settings → Spending**.

### Weather sources

Weather is always available. Open-Meteo is the default. Name a city, or ask about where you are: the first time, the system asks whether Divergent may use this device's location. On iPhone and iPad choose **Allow While Using App** to keep it, or **Allow Once** to be asked again another time. The forecast service gets the coordinates rounded to two decimal places, and Divergent doesn't store them. If you say no, the assistant asks which city instead. Routines never bring up the question.

You can also tell a bot where you live; it remembers, and you can see it in its **Memory**. **Settings → What Bots Can Do → Location** shows whether location is allowed; you change it in the system's settings. The forecast card shows the place, local time, source and up to seven days.

With [WeatherKit](https://developer.apple.com/weatherkit/), choose **Settings → Advanced → Weather → Apple Weather**. Apple receives the place or coordinates for the lookup. If that source becomes unavailable, the assistant asks you to choose a provider before sending the request elsewhere.

### Notifications

The app posts answers you didn't wait for (or that one couldn't be given, so you can open the Thread and choose **Try Again**), approvals, decision questions, reminders and routine results as local notifications while the Thread isn't on screen. On iPhone and iPad, allow notifications when the Thread or **Settings → Notifications** offers it. Timed reminders are scheduled with iOS ahead of time, so they fire while the app is suspended. On Android, choose **Turn On** in the card of a reminder or in **Settings → Notifications**. If you leave while a bot is answering, it goes on for about 30 seconds on iPhone and iPad, or three minutes on Android, and notifies you when it’s done. A longer answer goes on when you open the app.

If a bot needs you to choose between options, the alert shows the question. Tap to open the bot’s Thread and review the choices. The question stays open until you pick an option or it expires. Once the assistant confirms the choice, the card shows the option it accepted.
