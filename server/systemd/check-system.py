#!/usr/bin/env python3
"""sudo check-system.py <folder with divergent-server, divergent-keeper and examples/device> <divergent-relay> <derper>:
installs the server as DEVELOPMENT.md says ("Run a server"), and checks what only the system's systemd can do, which
check.py leaves out: the accounts, their folders, the manager's key as a credential, its permission to start the spaces'
units, the one folder it gets for backups, that it tells spaces apart by their accounts, and that a space sees nothing of the others.

It needs a machine without a server: it refuses to start when anything it would make is there already, and removes
everything it made at the end, also when it fails or is interrupted. If it is killed or the machine goes down, `sudo
check-system.py --clean` does that. The relay, derper and the devices run under the account that called sudo, and all of
them on this machine only. What stays is the journal's few lines."""
import json, os, pathlib, pwd, queue, re, shutil, signal, socket, subprocess, sys, tempfile, threading, time

here = pathlib.Path(__file__).resolve().parent
path = pathlib.Path
installed = path("/usr/lib/divergent")
units, passing = path("/etc/systemd/system"), path("/run/systemd/system")
rule, secret = path("/etc/polkit-1/rules.d/50-divergent.rules"), path("/etc/credstore.encrypted/divergent.secrets")
manager_unit, space_unit = "divergent-manager.service", "divergent-space@.service"
kept, spaces = path("/var/lib/private/divergent-manager"), path("/var/lib/private/divergent")
probe = path("/run/divergent-check")
# Says that what is installed is this check's, for --clean.
mark = installed / "check"
folders = [installed, kept, spaces, path("/var/lib/divergent"), path("/run/divergent"), probe, passing / f"{space_unit}.d", units / f"{manager_unit}.d"]
files = [units / manager_unit, units / space_unit, rule, secret, secret.with_suffix(".away"), path("/var/lib/divergent-manager"), passing / "divergent-check-look.service", passing / "divergent-check-other.service"]
failed = []


def run(*command, check=True, **more):
    done = subprocess.run([str(part) for part in command], capture_output=True, text=True, timeout=60, **more)
    if check and done.returncode:
        raise SystemExit(f"{' '.join(map(str, command))}: {done.stderr or done.stdout}")
    return done


def systemctl(*arguments, check=True):
    return run("systemctl", *arguments, check=check).stdout.strip()


def show(unit, what):
    return systemctl("show", unit, "-P", what)


def check(what, good, seen=""):
    print(f"{'ok  ' if good else 'FAIL'}  {what}{f': {seen}' if seen != '' else ''}", flush=True)
    if not good:
        failed.append(what)


def wait(what, look, seconds=20):
    until = time.time() + seconds
    while time.time() < until:
        if found := look():
            return found
        time.sleep(0.05)
    raise SystemExit(f"waited too long for {what}\n" + journal())


def journal():
    return run("journalctl", "-u", manager_unit, "-u", "divergent-space@*", "--since", f"@{int(began)}", "--no-pager", "-o", "cat").stdout


def there(what):
    return what.exists() or what.is_symlink()


def clean():
    systemctl("disable", "--now", manager_unit, check=False)
    for unit in ("divergent-space@*", "divergent-check-*"):
        systemctl("stop", unit, check=False)
    for file in files:
        file.unlink(missing_ok=True)
    systemctl("daemon-reload", check=False)
    systemctl("reset-failed", "divergent-*", check=False)
    # It names the backups' folder, which is in the caller's home.
    if mark.is_file() and (home := mark.read_text()):
        shutil.rmtree(home, ignore_errors=True)
    # The mark goes last.
    for folder in reversed(folders):
        if folder.is_dir():
            shutil.rmtree(folder)
    if left := [str(what) for what in folders + files if there(what)]:
        print("still there:", *left)
    return not left


if os.getuid() != 0:
    sys.exit("It installs system services: run it with sudo.")
if sys.argv[1:] == ["--clean"]:
    if not mark.exists():
        sys.exit("What is installed here, if anything, isn't from this check.")
    sys.exit(not clean())
programs, relay_program, derper = (path(argument).resolve() for argument in sys.argv[1:4])
if found := [str(what) for what in folders + files if there(what)]:
    sys.exit(f"There is a server on this machine, or what is left of one: {', '.join(found)}")
person = pwd.getpwnam(os.environ.get("SUDO_USER", "nobody"))
if person.pw_uid == 0:
    sys.exit("Run it with sudo from an ordinary account.")
own = {"user": person.pw_uid, "group": person.pw_gid, "extra_groups": [], "env": {"PATH": "/usr/bin", "HOME": person.pw_dir, "TS_DEBUG_USE_DERP_HTTP": "1"}}
signal.signal(signal.SIGTERM, lambda *_: sys.exit("ended"))
signal.signal(signal.SIGHUP, lambda *_: sys.exit("ended"))
began = time.time()
helpers = []


class Phone:
    """The example device, connected to the space."""
    def __init__(self):
        self.process = subprocess.Popen([device, "dial", work / "phone", work / "phone/address"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd="/", **own)
        self.said = queue.Queue()
        threading.Thread(target=lambda: [self.said.put(json.loads(line)) for line in self.process.stdout] + [self.said.put(None)], daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.kill(); self.process.wait()

    def ask(self, line, wanted=lambda m: m["type"] == "reply"):
        self.process.stdin.write((line if isinstance(line, str) else json.dumps(line)) + "\n"); self.process.stdin.flush()
        while (message := self.said.get(timeout=30)) is not None:
            if wanted(message):
                return message
        raise SystemExit("the space closed the tunnel\n" + journal())

    def is_open(self):
        return self.ask({"type": "hello"}, lambda m: m["type"] in ("state", "locked"))["type"] == "state"

    def has_note(self):
        return "ryokan" in json.dumps(self.ask({"type": "notes", "botId": "jarvis", "requestId": "notes"}, lambda m: m.get("requestId") == "notes"))


def phone(what):
    with Phone() as dialed:
        return what(dialed)


def server(*arguments, **more):
    return run(installed / "divergent-server", *arguments, check=False, **more)


def as_manager(*command):
    """Runs something under the manager's account, as a manager somebody took over would."""
    return run("systemd-run", "--quiet", "--wait", "--pipe", "--collect", "-p", "DynamicUser=yes", "-p", "User=divergent-manager", *command, check=False)


try:
    # ---- installing, as DEVELOPMENT.md says ----
    installed.mkdir(); mark.touch()
    run("install", "-Dm755", "-t", installed, programs / "divergent-server", programs / "divergent-keeper")
    run("install", "-Dm644", "-t", units, here / manager_unit, here / space_unit)
    run("install", "-Dm644", here / "divergent.rules", rule)
    run("mkdir", "-p", secret.parent)
    subprocess.run(["systemd-creds", "encrypt", "--name=divergent.secrets", "-", str(secret)], input=os.urandom(32), check=True, capture_output=True)
    # The relay's DERP server has no certificate here.
    (passing / f"{space_unit}.d").mkdir(parents=True)
    (passing / f"{space_unit}.d/check.conf").write_text("[Service]\nEnvironment=TS_DEBUG_USE_DERP_HTTP=1\n")
    systemctl("daemon-reload"); systemctl("enable", "--now", manager_unit)
    wait("the manager's socket", path("/run/divergent/manager.sock").exists)
    check("the manager starts, with its key from the encrypted credential", show(manager_unit, "ActiveState") == "active")

    # ---- the relay and derper, under the caller's account ----
    # Only that account writes here from now on.
    work = path(run("mktemp", "-d", "/tmp/divergent-system-XXXXXX", **own).stdout.strip())
    device = work / "device"
    run("cp", programs / "examples/device", device, **own)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0)); url = f"127.0.0.1:{free.getsockname()[1]}"
    region = {"RegionID": 900, "RegionCode": "loop", "RegionName": "Loopback", "Nodes": [{"Name": "900a", "RegionID": 900, "HostName": "127.0.0.1", "IPv4": "127.0.0.1", "IPv6": "none", "DERPPort": 3340, "STUNPort": 3478}]}
    run("tee", work / "region.json", input=json.dumps(region), **own)
    token = run(relay_program, "--data", work / "relay", "token", **own).stdout.strip()
    helper = lambda *command: helpers.append(subprocess.Popen([str(part) for part in command], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=work, **own))
    helper(relay_program, "--listen", url, "--data", work / "relay", "--derp-region", work / "region.json")
    helper(derper, "-dev", f"--verify-client-url=http://{url}/derp/admit", "--verify-client-url-fail-open=false")
    def answers(port):
        with socket.socket() as to:
            return to.connect_ex(("127.0.0.1", port)) == 0
    wait("the relay and derper", lambda: answers(int(url.split(":")[1])) and answers(3340))
    time.sleep(0.5)
    if any(one.poll() is not None for one in helpers):
        raise SystemExit("the relay or derper ended; is a port of theirs, 3340 or 3478, taken?")

    # ---- setting up ----
    asked = subprocess.Popen([installed / "divergent-server", "setup", "--relay", f"http://{url}", "--name", "Check"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    asked.stdin.write(token + "\n"); asked.stdin.close()
    silent = threading.Timer(40, asked.kill); silent.start()
    link = next((line for line in asked.stdout if line.startswith("divergent://")), "")
    silent.cancel()
    check("a server is set up: the manager may start the space's unit, and knows it by its account", link != "")
    if not link:
        raise SystemExit(journal())
    run(device, "new", work / "phone", "phone", **own)
    joined = run(device, "join", work / "phone", input=link, **own).stdout
    check("the first device joins with the code", '"joined"' in joined and asked.wait(20) == 0)
    def begin(dialed):
        fine = not dialed.is_open() and dialed.ask("unlock")["ok"] and dialed.is_open()
        dialed.ask({"type": "note-save", "requestId": "save", "botId": "jarvis", "title": "Kyoto", "body": "Book the ryokan"}, lambda m: m.get("requestId") == "save")
        return fine and dialed.has_note()
    check("it unlocks the space and keeps a note there", phone(begin))
    space = systemctl("list-units", "--no-legend", "--plain", "divergent-space@*").split()[0]
    name = space.removeprefix("divergent-space@").removesuffix(".service")

    # ---- the accounts ----
    keeper, manager = int(show(space, "MainPID")), int(show(manager_unit, "MainPID"))
    owner = lambda pid: path(f"/proc/{pid}").stat().st_uid
    accounts = [pwd.getpwuid(owner(pid)).pw_name for pid in (manager, keeper)]
    check("each has an account of its own", accounts == ["divergent-manager", f"divergent-{name}"] and 0 not in (owner(manager), owner(keeper)), " ".join(accounts))
    # On the disk they belong to "nobody": systemd maps them to the account inside the unit. So others are tried, that one too.
    nobody = {**own, "user": 65534, "group": 65534}
    opened = [f"{folder} by {who['user']}" for folder in (kept, spaces / name) for who in (own, nobody) if run("ls", folder, check=False, **who).returncode == 0]
    modes = [oct(folder.stat().st_mode & 0o777) for folder in (kept.parent, kept, spaces / name)]
    check("and a folder no other account can open", opened == [] and modes == ["0o700"] * 3, " ".join(opened + modes))
    said = server("status", **own)
    check("an ordinary account can't ask the manager", said.returncode == 2 and "administrator" in said.stderr, said.stderr.strip())

    # ---- what the manager's account may do ----
    (passing / "divergent-check-other.service").write_text("[Service]\nType=oneshot\nRemainAfterExit=yes\nExecStart=/usr/bin/true\n")
    systemctl("daemon-reload")
    said = as_manager("systemctl", "--no-ask-password", "start", "divergent-check-other.service")
    check("the manager's account can't start another unit", said.returncode != 0 and show("divergent-check-other.service", "ActiveState") == "inactive", said.stderr.strip().splitlines()[0] if said.stderr else "")
    check("nor have systemd read its units again", as_manager("systemctl", "--no-ask-password", "daemon-reload").returncode != 0)

    # ---- what another space sees: a program under the unit's own settings ----
    probe.mkdir()
    (probe / "look.py").write_text(f"""
import os, socket, json
def can(what):
    try:
        what(); return True
    except OSError:
        return False
def ask(message):
    with socket.socket(socket.AF_UNIX) as to:
        to.settimeout(5); to.connect("/run/divergent/manager.sock"); to.sendall(json.dumps(message).encode() + b"\\n")
        try:
            return to.recv(4096).decode()
        except OSError as error:
            return "" if isinstance(error, ConnectionResetError) else str(error)
print(json.dumps({{
    "account": os.getuid(),
    "writes": can(lambda: open(os.environ["STATE_DIRECTORY"] + "/x", "w")),
    "processes": [pid for pid in ("{manager}", "{keeper}") if os.path.exists("/proc/" + pid)],
    "folders": [folder for folder in ("{kept}", "{spaces / name}", "/run/credentials/{manager_unit}", "{person.pw_dir}/.") if can(lambda: os.listdir(folder)) and os.listdir(folder)],
    "as the other": ask({{"type": "space", "id": "{name}"}}),
    "as the administrator": ask({{"type": "status"}}),
}}))
""")
    text = (units / space_unit).read_text().replace("%i", "checklook")
    text = re.sub(r"^ExecStart=.*", f"ExecStart=/usr/bin/python3 -I {probe}/look.py", text, flags=re.M)
    text = re.sub(r"^StandardOutput=.*", f"StandardOutput=file:{probe}/seen", text, flags=re.M).replace("Type=exec", "Type=oneshot").replace("Restart=on-failure", "Restart=no")
    (passing / "divergent-check-look.service").write_text(text)
    systemctl("daemon-reload"); systemctl("start", "divergent-check-look.service")
    seen = json.loads((probe / "seen").read_text())
    check("another space can write its own folder", seen["writes"] and seen["account"] not in (0, owner(keeper), owner(manager)))
    check("and sees neither the others' processes nor their folders, nor the manager's key", seen["processes"] == seen["folders"] == [], f"{seen['processes'] + seen['folders'] or ''}")
    check("it can't say it is another space, nor the administrator", seen["as the other"] == "" and "administrator" in seen["as the administrator"] and "status" not in seen["as the administrator"])

    # ---- crash, update, a manager that is gone, starting with the machine ----
    group = path("/sys/fs/cgroup" + show(space, "ControlGroup"))
    def child(before=0):
        return wait("the space", lambda: next((int(pid) for pid in (group / "cgroup.procs").read_text().split() if int(pid) not in (keeper, before)), None))
    first = child(); os.kill(first, signal.SIGKILL); second = child(first)
    check("a crash of the space leaves it unlocked", phone(Phone.has_note))
    systemctl("reload", space); child(second)
    check("and so does an update", phone(Phone.has_note) and int(show(space, "MainPID")) == keeper)
    try:
        (group / "memory.reclaim").write_text("64M")
    except OSError:
        pass  # It couldn't take back that much.
    check("none of it is swapped when memory is short", (group / "memory.swap.current").read_text().strip() == "0")
    systemctl("kill", "--signal=KILL", manager_unit)
    wait("the manager to come back", lambda: show(manager_unit, "MainPID") not in ("0", str(manager)))
    wait("the space to come back to it", lambda: "unlocked, 1 devices" in server("status").stdout)
    check("a manager that comes back finds the space unlocked", phone(Phone.has_note) and int(show(space, "MainPID")) == keeper)
    systemctl("stop", manager_unit, space)
    gone = lambda account: run("getent", "passwd", account, check=False).returncode != 0
    check("stopped, their accounts are gone", gone("divergent-manager") and gone(f"divergent-{name}"))

    secret.rename(secret.with_suffix(".away")); systemctl("start", manager_unit, check=False)
    wait("the manager to give up", lambda: show(manager_unit, "ActiveState") == "failed")
    check("without its key the manager doesn't start, and doesn't try again", show(manager_unit, "NRestarts") == "0")
    secret.with_suffix(".away").rename(secret)

    check("the manager starts with the machine, and the spaces only through it", systemctl("is-enabled", manager_unit) == "enabled" and systemctl("is-enabled", space, check=False) == "static")
    systemctl("start", manager_unit)
    wait("the space", lambda: "locked, 1 devices" in server("status").stdout)
    check("started again it brings the space, locked", not phone(Phone.is_open))
    check("and nothing was lost", phone(lambda dialed: dialed.ask("unlock")["ok"] and dialed.has_note()))

    # ---- backups, in a home folder the manager's unit doesn't see otherwise ----
    home = path(run("mktemp", "-d", path(person.pw_dir) / ".cache/divergent check-XXXXXX", **own).stdout.strip())
    mark.write_text(str(home))
    keeper = int(show(space, "MainPID"))
    asked = subprocess.Popen([installed / "divergent-server", "backup", "--folder", home / "backups"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    code = next((line.strip() for line in asked.stdout if line.startswith("    ")), "")
    said = asked.communicate(code[-4:] + "\n", timeout=60)
    copies = lambda: sorted(file.name for file in (home / "backups").rglob("*.divergent*"))
    check("backups are made in a folder of somebody's home", asked.returncode == 0 and len(copies()) == 2, said[1].strip().splitlines()[-1] if asked.returncode else "")
    check("the space went on meanwhile", phone(Phone.has_note) and int(show(space, "MainPID")) == keeper)
    unseen = as_manager("-p", "ProtectHome=yes", "-p", f'BindPaths="{home}/backups":/run/divergent/backups', "sh", "-c", f'ls /run/divergent/backups/server && ! ls "{home}"')
    check("and with the unit's settings the manager's account sees that folder, and nothing else there", unseen.returncode == 0 and ".divergentserver" in unseen.stdout, unseen.stderr.strip().splitlines()[-1] if unseen.returncode else "")
    systemctl("stop", manager_unit, space)
    # As after a restart in which the account became another number.
    run("chown", "-R", "12345", home / "backups"); systemctl("start", manager_unit)
    wait("the space", lambda: "locked, 1 devices" in server("status").stdout)
    again = server("backup")
    check("also when the manager's account is another number, and the space locked", again.returncode == 0, again.stderr.strip())

    # ---- all is lost but the backups ----
    systemctl("stop", manager_unit, space)
    for folder in (kept, spaces / name):
        shutil.rmtree(folder)
    subprocess.run(["systemd-creds", "encrypt", "--name=divergent.secrets", "-", str(secret)], input=os.urandom(32), check=True, capture_output=True)
    systemctl("start", manager_unit)
    wait("the manager", lambda: server("status").returncode == 0)
    back = server("restore", "--folder", home / "backups", input=code + "\n")
    check("a new server becomes the old one with the backups and the code", back.returncode == 0, back.stderr.strip().splitlines()[-1] if back.returncode else "")
    wait("the space", lambda: "locked, 1 devices" in server("status").stdout)
    check("and the phone finds its space there, with its note", phone(lambda dialed: not dialed.is_open() and dialed.ask("unlock")["ok"] and dialed.has_note()))

    # ---- what is on the disk ----
    systemctl("stop", manager_unit, space)
    key = run("cat", work / "phone/space-key", **own).stdout.strip()
    telling = [word.encode() for word in (token, key, code, "ryokan", "Kyoto", "privkey:")]
    stored = [file for folder in (kept, spaces, home) for file in folder.rglob("*") if file.is_file()]
    open_ones = [str(file) for file in stored if any(word in file.read_bytes() for word in telling)]
    check("neither keys nor what is in the space is readable on the disk", len(stored) > 3 and not open_ones, f"{len(stored)} files{' ' + ' '.join(open_ones) if open_ones else ''}")
    logged = journal()
    check("nor in the journal", logged != "" and not any(word.decode() in logged for word in telling) and '"type"' not in logged)
    if failed:
        print(logged)
finally:
    for ending in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(ending, signal.SIG_IGN)
    for one in helpers:
        one.kill(); one.wait()
    if "work" in globals():
        run("rm", "-r", work, check=False, **own)
    check("nothing is left behind", clean())
sys.exit(1 if failed else 0)
