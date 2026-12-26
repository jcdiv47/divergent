use super::super::files::PlainFiles;
use super::*;

fn key(byte: u8) -> Key {
    Key::of(&[byte; 32]).unwrap()
}

/// An empty folder of the test's own, removed when the test passed.
struct Folder(PathBuf);

impl std::ops::Deref for Folder {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn folder(name: &str) -> Folder {
    let dir = std::env::temp_dir().join(format!("divergent-sealed-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    Folder(dir)
}

fn open(dir: &Path) -> Space {
    Space::open(&dir.join("space"), key(7)).unwrap()
}

/// Every file of a folder with its bytes.
fn disk(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    names(dir).unwrap().into_iter().map(|name| (name.clone(), std::fs::read(dir.join(name)).unwrap())).collect()
}

fn text(space: &Space, path: &str) -> Option<String> {
    space.read(Root::Vault, path).unwrap().map(|bytes| String::from_utf8(bytes).unwrap())
}

fn sealed_file(space: &Space, path: &str) -> PathBuf {
    space.dir.join(&space.state.read().unwrap().index[path].file)
}

/// A dataset and a runtime store with a row each.
fn fill(space: &Space) {
    space.write(Root::Vault, "Jarvis/Facts.md", b"Likes window seats").unwrap();
    space.write(Root::Vault, "Jarvis/notes/2026-12 Kyoto.md", b"Book the ryokan").unwrap();
    space.open_dataset("spending.sqlite", Open::Write).unwrap().execute_batch("CREATE TABLE expenses (what TEXT); INSERT INTO expenses VALUES ('ryokan');").unwrap();
    let store = space.open_store("store/runtime.sqlite", Open::Write).unwrap();
    store.execute_batch("PRAGMA journal_mode = WAL; CREATE TABLE said (what TEXT); INSERT INTO said VALUES ('ryokan');").unwrap();
    // Killed: its last writes are still in the write-ahead log.
    std::mem::forget(store);
}

fn check_filled(space: &Space) {
    assert_eq!(text(space, "Jarvis/Facts.md").unwrap(), "Likes window seats");
    assert_eq!(text(space, "Jarvis/notes/2026-12 Kyoto.md").unwrap(), "Book the ryokan");
    for (connection, table) in [(space.open_dataset("spending.sqlite", Open::Read), "expenses"), (space.open_store("store/runtime.sqlite", Open::Write), "said")] {
        let what: String = connection.unwrap().query_row(&format!("SELECT what FROM {table}"), [], |row| row.get(0)).unwrap();
        assert_eq!(what, "ryokan");
    }
}

#[test]
fn a_sealed_vault_answers_as_a_plain_one() {
    let dir = folder("same");
    let plain = PlainFiles::new(dir.join("tenant"), dir.join("vault"), dir.join("data"));
    let sealed = open(&dir);
    let both: [&dyn Files; 2] = [&plain, &sealed];
    for files in both {
        for path in ["Jarvis/Facts.md", "Jarvis/notes/a.md", "Jarvis/notes/ü 京都.md", "Jarvis/assets/2026/12/x.jpg", "skills/s.md", ".hidden/deep/x", "Jarvis/.odd/x", "Import/README.md"] {
            files.write(Root::Vault, path, path.as_bytes()).unwrap();
        }
        files.write(Root::Vault, "./Jarvis//Facts.md", b"changed").unwrap();
        files.write(Root::Data, "spending.md", b"").unwrap();
        files.remove(Root::Vault, "Jarvis/notes/a.md").unwrap();
        files.remove(Root::Vault, "Jarvis/notes/a.md").unwrap();
    }
    // Times and the sizes of folders differ.
    let look = |stat: Json| (stat["path"].as_str().unwrap().to_owned(), stat["dir"].as_bool().unwrap(), if stat["dir"] == true { 0 } else { stat["size"].as_u64().unwrap() });
    for (path, recursive) in [(".", true), (".", false), ("", true), ("Jarvis", true), ("Jarvis", false), ("Jarvis/assets", true), ("none", true)] {
        let [a, b] = both.map(|files| files.list(Root::Vault, path, recursive).unwrap().into_iter().map(look).collect::<BTreeSet<_>>());
        assert_eq!(a, b, "{path} {recursive}");
        assert!(!a.is_empty() || path == "none");
    }
    for path in ["Jarvis/Facts.md", "Jarvis", "Jarvis/notes/a.md", "Import", "none", "Jarvis/Facts.md/x"] {
        let [a, b] = both.map(|files| (files.stat(Root::Vault, path).unwrap().map(look), files.read(Root::Vault, path).ok()));
        assert_eq!(a.0, b.0, "{path}");
        assert!(a.1 == b.1 || a.0.is_some_and(|(_, dir, _)| dir) || path.ends_with("/x"), "{path}");
    }
    for path in ["../x", "/etc/passwd", "a/../../x"] {
        for files in both {
            assert!(files.read(Root::Vault, path).is_err() && files.write(Root::Vault, path, b"").is_err() && files.stat(Root::Data, path).is_err(), "{path}");
        }
    }
    // A file isn't a folder too.
    for files in both {
        assert!(files.write(Root::Vault, "Jarvis/Facts.md/x", b"").is_err());
        assert!(files.write(Root::Vault, "Jarvis", b"").is_err());
        assert!(files.version("Jarvis/Facts.md").unwrap().is_some() && files.version("none").unwrap().is_none());
    }
}

#[test]
fn it_opens_again_and_the_disk_tells_nothing() {
    let dir = folder("disk");
    let space = open(&dir);
    fill(&space);
    // The same folder opened twice, as only a test does.
    SealedKeys(Arc::new(open(&dir))).set("openai", "sk-ryokan").unwrap();
    space.set_record("webhooks.json", r#"{"port":8123}"#).unwrap();
    drop(space);
    let space = open(&dir);
    check_filled(&space);
    assert_eq!(space.record("webhooks.json").unwrap(), r#"{"port":8123}"#);
    let mut lengths = HashSet::new();
    for (name, bytes) in disk(&dir.join("space")) {
        assert!(name == MARK || belongs(&name) || name.ends_with("-shm"), "{name}");
        for word in ["ryokan", "Kyoto", "Jarvis", "window", "expenses", "spending", "webhook", "8123", "openai", "SQLite format", "CREATE TABLE"] {
            assert!(!bytes.windows(word.len()).any(|part| part == word.as_bytes()), "{word} in {name}");
        }
        if is_sealed_name(&name) {
            lengths.insert(u32::from_be_bytes(bytes[2 * WRAPPED..2 * WRAPPED + 4].try_into().unwrap()));
        }
    }
    // However long a path is.
    assert_eq!(lengths, HashSet::from([HEADER_STEP as u32]));
}

#[test]
fn another_key_opens_nothing_and_changes_nothing() {
    let dir = folder("wrong");
    fill(&open(&dir));
    let before = disk(&dir.join("space"));
    assert_eq!(Space::open(&dir.join("space"), key(8)).err(), Some(Refused::WrongKey));
    assert_eq!(disk(&dir.join("space")), before);
    // Without its mark a space isn't taken for a new one.
    std::fs::remove_file(dir.join("space").join(MARK)).unwrap();
    assert!(matches!(Space::open(&dir.join("space"), key(8)).err(), Some(Refused::Failed(_))));
    check_filled(&{
        std::fs::write(dir.join("space").join(MARK), &before[MARK]).unwrap();
        open(&dir)
    });
}

#[test]
fn a_file_changed_or_swapped_on_disk_doesnt_open() {
    let dir = folder("changed");
    let space = open(&dir);
    for (path, content) in [("a.md", "first"), ("b.md", "second"), ("c.md", "third")] {
        space.write(Root::Vault, path, content.as_bytes()).unwrap();
    }
    let [a, b] = ["vault/a.md", "vault/b.md"].map(|path| sealed_file(&space, path));
    let whole = std::fs::read(&a).unwrap();
    let mut said = 0;
    for at in (0..whole.len()).step_by(37).chain([whole.len() - 1]) {
        let mut bytes = whole.clone();
        bytes[at] ^= 1;
        std::fs::write(&a, bytes).unwrap();
        match space.read(Root::Vault, "a.md") {
            // One copy of the key may be damaged: the other still opens the file.
            Ok(content) => assert!(at < 2 * WRAPPED && content.unwrap() == b"first", "{at}"),
            Err(error) => {
                assert!(error.contains("changed or damaged"));
                said += 1;
            }
        }
    }
    assert!(said > 5);
    std::fs::write(&a, &whole[..whole.len() - 1]).unwrap();
    assert!(space.read(Root::Vault, "a.md").is_err());
    // Another file of the same space in its place.
    std::fs::copy(&b, &a).unwrap();
    assert!(space.read(Root::Vault, "a.md").is_err());
    drop(space);
    // The rest opens without it.
    let space = open(&dir);
    assert_eq!((text(&space, "a.md"), text(&space, "b.md").as_deref(), text(&space, "c.md").as_deref()), (None, Some("second"), Some("third")));
}

#[test]
fn a_database_is_opened_with_its_own_key_only() {
    let dir = folder("database");
    let space = open(&dir);
    assert!(space.open_dataset("spending.sqlite", Open::Read).is_err());
    assert_eq!(space.stat(Root::Data, "spending.sqlite").unwrap(), None);
    fill(&space);
    assert!(space.stat(Root::Data, "spending.sqlite").unwrap().unwrap()["size"].as_u64().unwrap() > 0);
    assert!(space.write(Root::Data, "spending.sqlite", b"x").is_err());
    let db = space.state.read().unwrap().index["data/spending.sqlite"].db.clone().unwrap();
    assert!(open_with(&space.dir.join(format!("{db}.db")), Open::Read, &[7; 32]).is_err());
    // One changed byte of a page is noticed.
    let file = space.dir.join(format!("{db}.db"));
    let mut bytes = std::fs::read(&file).unwrap();
    let last = bytes.len() - 100;
    bytes[last] ^= 1;
    std::fs::write(&file, bytes).unwrap();
    let read = space.open_dataset("spending.sqlite", Open::Read).unwrap().query_row("SELECT what FROM expenses", [], |row| row.get::<_, String>(0));
    assert!(read.is_err());
    space.remove(Root::Data, "spending.sqlite").unwrap();
    assert!(!file.exists() && space.open_dataset("spending.sqlite", Open::Read).is_err());
}

#[test]
fn an_imported_database_opens_from_memory() {
    let dir = folder("import");
    let space = open(&dir);
    for mode in ["DELETE", "WAL"] {
        let file = dir.join(format!("{mode}.sqlite"));
        let made = Connection::open(&file).unwrap();
        made.execute_batch(&format!("PRAGMA journal_mode = {mode}; CREATE TABLE t (x); INSERT INTO t VALUES (5);")).unwrap();
        drop(made);
        space.write(Root::Vault, "Import/bank.sqlite", &std::fs::read(&file).unwrap()).unwrap();
        let import = space.open_import("bank.sqlite").unwrap();
        assert_eq!(import.query_row("SELECT x FROM t", [], |row| row.get::<_, i64>(0)).unwrap(), 5, "{mode}");
        assert!(import.execute("INSERT INTO t VALUES (6)", []).is_err());
    }
}

#[test]
fn a_new_space_key_wraps_the_keys_again_and_encrypts_nothing() {
    let dir = folder("rekey");
    let at = dir.join("space");
    let space = open(&dir);
    fill(&space);
    let before = disk(&at);
    space.rekey(key(9)).unwrap();
    // It goes on without being opened again.
    assert_eq!(text(&space, "Jarvis/Facts.md").unwrap(), "Likes window seats");
    space.write(Root::Vault, "new.md", b"new").unwrap();
    space.remove(Root::Vault, "new.md").unwrap();
    assert!(space.has_key(&key(9)) && !space.has_key(&key(7)));
    let after = disk(&at);
    assert_eq!(before.keys().collect::<Vec<_>>(), after.keys().collect::<Vec<_>>());
    for (name, bytes) in &after {
        if is_sealed_name(name) {
            assert_eq!(before[name][2 * WRAPPED..], bytes[2 * WRAPPED..], "{name}");
            for copy in 0..2 {
                assert!(unwrap(&key(7), &bytes[copy * WRAPPED..(copy + 1) * WRAPPED], name).is_none());
            }
        } else if name != MARK {
            assert!(before[name] == *bytes, "{name}");
        }
    }
    drop(space);
    assert_eq!(Space::open(&at, key(7)).err(), Some(Refused::WrongKey));
    check_filled(&Space::open(&at, key(9)).unwrap());
}

/// The power can go at any moment of replacing the key.
#[test]
fn an_interrupted_new_key_goes_on_at_the_next_opening() {
    let dir = folder("interrupted");
    let at = dir.join("space");
    let space = open(&dir);
    fill(&space);
    let id = space.id.clone();
    drop(space);
    let start = disk(&at);
    let files: Vec<String> = start.keys().filter(|name| is_sealed_name(name)).cloned().collect();
    assert!(files.len() >= 4);
    for step in 0..=2 * files.len() {
        for torn in [false, true] {
            for (name, bytes) in &start {
                std::fs::write(at.join(name), bytes).unwrap();
            }
            Mark::new(&id, &key(9), Some(&key(7))).unwrap().write(&at).unwrap();
            let (copy, done) = (step / files.len(), step % files.len());
            if copy > 0 {
                rewrap(&at, &files, &key(9), &key(7), 0).unwrap();
            }
            if copy < 2 {
                rewrap(&at, &files[..done], &key(9), &key(7), copy).unwrap();
                if torn {
                    // The copy that was being written is nonsense.
                    let file = OpenOptions::new().write(true).open(at.join(&files[done])).unwrap();
                    file.write_all_at(&[0xaa; 40], (copy * WRAPPED) as u64).unwrap();
                }
            }
            assert_eq!(Space::open(&at, key(7)).err(), Some(Refused::WrongKey));
            check_filled(&Space::open(&at, key(9)).unwrap());
            // And it is finished: both copies are under the new key alone.
            assert!(Mark::read(&at).ok().unwrap().unwrap().old.is_none());
            for name in &files {
                let bytes = std::fs::read(at.join(name)).unwrap();
                assert!((0..2).all(|copy| unwrap(&key(9), &bytes[copy * WRAPPED..(copy + 1) * WRAPPED], name).is_some()), "{step} {torn}");
            }
        }
    }
}

#[test]
fn a_removed_bots_folder_stays_for_thirty_days() {
    let dir = folder("deleted");
    let space = open(&dir);
    fill(&space);
    space.write(Root::Vault, "Jarvis 2/Facts.md", b"another bot").unwrap();
    assert_eq!(space.trash("none").unwrap(), "gone");
    assert!(space.trash(".").is_err() && space.trash("../data").is_err() && space.trash(".deleted").is_err());
    assert_eq!(space.trash("Jarvis").unwrap(), "trash");
    assert_eq!(space.stat(Root::Vault, "Jarvis").unwrap(), None);
    assert_eq!(text(&space, "Jarvis 2/Facts.md").unwrap(), "another bot");
    drop(space);
    let space = open(&dir);
    let kept = |space: &Space| space.state.read().unwrap().below(DELETED);
    assert_eq!(kept(&space).len(), 2);
    let path = kept(&space)[0].clone();
    assert_eq!(text(&space, path.strip_prefix("vault/").unwrap()).unwrap(), "Likes window seats");
    let day = 24.0 * 60.0 * 60.0 * 1000.0;
    space.erase_deleted(now_ms() + 29.0 * day).unwrap();
    assert_eq!(kept(&space).len(), 2);
    space.erase_deleted(now_ms() + 31.0 * day).unwrap();
    assert!(kept(&space).is_empty());
    assert_eq!(text(&space, "Jarvis 2/Facts.md").unwrap(), "another bot");
}

#[test]
fn a_folder_half_moved_when_the_power_went_is_moved_whole() {
    let dir = folder("moving");
    let space = open(&dir);
    fill(&space);
    let record = json!({ "from": "vault/Jarvis", "to": "vault/.deleted/99999999999999/Jarvis" }).to_string();
    {
        let mut state = space.state.write().unwrap();
        state.write(&space.dir, MOVING, record.as_bytes(), None).unwrap();
        state.rename(&space.dir, "vault/Jarvis/Facts.md", "vault/.deleted/99999999999999/Jarvis/Facts.md").unwrap();
    }
    // And a file that was only half written.
    std::fs::write(space.dir.join(format!("{}.tmp", "a".repeat(32))), "half").unwrap();
    drop(space);
    let space = open(&dir);
    let state = space.state.read().unwrap();
    assert!(state.below("vault/Jarvis").is_empty() && !state.index.contains_key(MOVING));
    assert_eq!(state.below(DELETED).len(), 2);
    assert!(names(&space.dir).unwrap().iter().all(|name| !name.ends_with(".tmp")));
}

#[test]
fn an_archive_is_a_locked_copy_of_the_space() {
    let dir = folder("archive");
    let at = dir.join("space");
    let space = open(&dir);
    fill(&space);
    // Open, with a writer at work.
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let store = space.open_store("store/runtime.sqlite", Open::Write).unwrap();
            for n in 0..200 {
                store.execute("INSERT INTO said VALUES (?1)", [format!("more {n}")]).unwrap();
                space.write(Root::Vault, "Jarvis/notes/busy.md", n.to_string().as_bytes()).unwrap();
            }
        });
        for n in 0..3 {
            space.archive(&dir.join(format!("open{n}.divergentspace"))).unwrap();
        }
        writer.join().unwrap();
    });
    assert!(!at.with_extension("copying").exists());
    drop(space);
    // And locked, by a process that has no key.
    archive_locked(&at, &dir.join("locked.divergentspace")).unwrap();
    for name in ["open0", "open1", "open2", "locked"] {
        let archive = dir.join(format!("{name}.divergentspace"));
        let bytes = std::fs::read(&archive).unwrap();
        for word in ["ryokan", "Kyoto", "SQLite format"] {
            assert!(!bytes.windows(word.len()).any(|part| part == word.as_bytes()), "{word} in {name}");
        }
        let to = dir.join(format!("{name}-restored"));
        restore_archive(&archive, &to).unwrap();
        assert_eq!(Space::open(&to, key(8)).err(), Some(Refused::WrongKey));
        let restored = Space::open(&to, key(7)).unwrap();
        check_filled(&restored);
        assert!(restore_archive(&archive, &to).is_err());
    }
    // What is beside the space comes along, from both kinds, and an interrupted copy leaves nothing.
    std::fs::write(dir.join("roster.json"), "[1]").unwrap();
    std::fs::write(dir.join("other.json"), "{}").unwrap();
    let open_again = open(&dir);
    for (n, make) in [&(|to: &Path| open_again.archive(to)) as &dyn Fn(&Path) -> Result<u64, String>, &|to: &Path| archive_locked(&at, to)].into_iter().enumerate() {
        let (file, to) = (dir.join(format!("beside{n}.divergentspace")), dir.join(format!("elsewhere{n}")));
        make(&file).unwrap();
        std::fs::create_dir(&to).unwrap();
        restore_archive(&file, &to.join("space")).unwrap();
        assert_eq!(names(&to).unwrap(), ["roster.json", "space"]);
        assert!(!to.join("space/roster.json").exists());
    }
    assert!(open_again.archive_to(&mut Vec::new(), &AtomicBool::new(true)).is_err() && !at.with_extension("copying").exists());
    // Sent from one process to another: cut off, it isn't kept.
    let mut sent = Vec::new();
    open_again.archive_to(&mut sent, &AtomicBool::new(false)).unwrap();
    let kept = dir.join("sent.divergentspace");
    assert!(keep_archive(&mut &sent[..sent.len() - 1], &kept).is_err() && !kept.exists() && !kept.with_extension("partial").exists());
    assert_eq!(keep_archive(&mut sent.as_slice(), &kept).unwrap(), sent.len() as u64);
    drop(open_again);

    let archive = dir.join("locked.divergentspace");
    let whole = std::fs::read(&archive).unwrap();
    for at in [3, 20, whole.len() / 2, whole.len() - 1] {
        let mut bytes = whole.clone();
        bytes[at] ^= 1;
        std::fs::write(&archive, bytes).unwrap();
        assert!(restore_archive(&archive, &dir.join("damaged")).is_err(), "{at}");
    }
    std::fs::write(&archive, &whole[..whole.len() - 40]).unwrap();
    assert!(restore_archive(&archive, &dir.join("damaged")).is_err());
    assert!(!dir.join("damaged").exists() && !dir.join("damaged.restoring").exists());
    // Only a space's own names are written, whatever an archive says.
    for name in ["../escape", "/tmp/escape", "space.db", "x", "0123456789abcdef0123456789abcdef.sh", "0123456789abcdef0123456789abcdef."] {
        assert!(!belongs(name), "{name}");
    }
}

#[test]
fn an_export_is_plain_files_and_databases() {
    let dir = folder("export");
    let space = open(&dir);
    fill(&space);
    space.open_dataset("spending.sqlite", Open::Write).unwrap().execute_batch("PRAGMA user_version = 3").unwrap();
    space.write(Root::Data, "spending.md", b"What I spent").unwrap();
    space.write(Root::Vault, "Old/x.md", b"old").unwrap();
    space.trash("Old").unwrap();
    SealedKeys(Arc::new(open(&dir))).set("openai", "sk").unwrap();
    let to = dir.join("export");
    space.export(&to).unwrap();
    assert_eq!(std::fs::read_to_string(to.join("Vault/Jarvis/notes/2026-12 Kyoto.md")).unwrap(), "Book the ryokan");
    assert_eq!(std::fs::read_to_string(to.join("Datasets/spending.md")).unwrap(), "What I spent");
    let plain = Connection::open(to.join("Datasets/spending.sqlite")).unwrap();
    assert_eq!(plain.query_row("SELECT what FROM expenses", [], |row| row.get::<_, String>(0)).unwrap(), "ryokan");
    assert_eq!(plain.query_row("PRAGMA user_version", [], |row| row.get::<_, i64>(0)).unwrap(), 3);
    // Neither keys nor what was deleted, nor the runtime store.
    assert_eq!(names(&to).unwrap(), ["Datasets", "Vault"]);
    assert_eq!(names(&to.join("Vault")).unwrap(), ["Jarvis"]);
    assert!(space.export(&to).is_err());
}

#[test]
fn keys_are_sealed_and_a_restore_forgets_what_it_should() {
    let dir = folder("keys");
    let space = Arc::new(open(&dir));
    let keys = SealedKeys(space.clone());
    assert_eq!(keys.read("openai"), Ok(None));
    for name in ["openai", "private-webhook-key"] {
        keys.set(name, "sk-1").unwrap();
    }
    keys.set("openai", "sk-2").unwrap();
    assert_eq!(keys.read("openai"), Ok(Some("sk-2".into())));
    for name in ["", "../openai", "a/b", "."] {
        assert!(keys.set(name, "k").is_err() && keys.read(name).is_err(), "{name}");
    }
    space.set_record("webhooks.json", "{}").unwrap();
    // Out of the reach of the bindings, which name only the vault and the datasets.
    assert!(space.read(Root::Vault, "keys/openai").unwrap().is_none() && space.read(Root::Vault, "../keys/openai").is_err());
    assert!(space.open_store("keys/openai", Open::Write).is_err() && space.open_store("store/../keys/openai", Open::Read).is_err());
    reset_after_restore(&space).unwrap();
    assert!(space.record("webhooks.json").is_none());
    assert_eq!((keys.read("private-webhook-key"), keys.read("openai")), (Ok(None), Ok(Some("sk-2".into()))));
    keys.delete("openai").unwrap();
    keys.delete("openai").unwrap();
    assert_eq!(keys.read("openai"), Ok(None));
}
