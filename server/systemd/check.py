#!/usr/bin/env python3
"""check.py <folder with divergent-server, divergent-keeper and examples/device> <derper>: runs the space's unit under your own systemd, which needs
no administrator, and checks what it promises: locking, crashes, updates, running out of memory, swap, the sandbox, and that a device gets
through its tunnel (over a DERP server on this machine, the program named second). Then the same with the manager's unit:
setting a server up, its first device, and that a manager that is gone locks nobody out.

What a user's systemd can't do is left out, for check-system.py to check: the account of its own (DynamicUser),
its folder, the manager's key as a credential, its permission to
start the spaces' units (divergent.rules), that it tells spaces apart by their accounts, and that it can't
see other accounts' processes. Everything it makes is below one temporary folder and gone afterwards."""
import base64, http.server, json, os, pathlib, re, select, shutil, subprocess, sys, tempfile, threading, time

programs, derper = (pathlib.Path(argument).resolve() for argument in sys.argv[1:3])
here = pathlib.Path(__file__).resolve().parent
work = pathlib.Path(tempfile.mkdtemp(prefix="divergent-unit-", dir="/tmp"))
relay = None
units = pathlib.Path(os.environ["XDG_RUNTIME_DIR"]) / "systemd/user"
name = f"divergent-check-{os.getpid()}"
key = base64.b64encode(b"\x07" * 32).decode()
failed = []


def systemctl(*arguments, check=True):
    return subprocess.run(["systemctl", "--user", *arguments], check=check, capture_output=True, text=True).stdout.strip()


def check(what, good, seen=""):
    print(f"{'ok  ' if good else 'FAIL'}  {what}{f': {seen}' if seen != '' else ''}", flush=True)
    if not good:
        failed.append(what)


def wait(what, look, seconds=10):
    until = time.time() + seconds
    while time.time() < until:
        found = look()
        if found:
            return found
        time.sleep(0.02)
    raise SystemExit(f"waited too long for {what}\n" + journal())


def left():
    return systemctl("list-units", "--all", "--no-legend", f"{name}*")


def journal():
    return subprocess.run(["journalctl", "--user", "-u", name, "-n", "40", "--no-pager", "-o", "cat"], capture_output=True, text=True).stdout


class Unit:
    def __init__(self):
        for pipe in ("in", "out"):
            os.mkfifo(work / pipe)
        # Both ends, so that neither side waits for the other or ends with it.
        self.put, self.get, self.rest, self.asked = os.open(work / "in", os.O_RDWR), os.open(work / "out", os.O_RDWR), b"", 0

    def say(self, message):
        os.write(self.put, (json.dumps(message) + "\n").encode())

    def next(self, wanted, seconds=20):
        until = time.time() + seconds
        while time.time() < until:
            while b"\n" in self.rest:
                line, self.rest = self.rest.split(b"\n", 1)
                message = json.loads(line)
                if wanted(message):
                    return message
            if select.select([self.get], [], [], 0.1)[0]:
                self.rest += os.read(self.get, 1 << 16)
        raise SystemExit("the space went silent\n" + journal())

    def ask(self, **message):
        self.asked += 1
        self.say({**message, "requestId": f"r{self.asked}"})
        return self.next(lambda m: m.get("requestId") == f"r{self.asked}" and m["type"] == "reply")

    def open(self):
        self.say({"type": "hello"})
        return self.next(lambda m: m["type"] in ("state", "locked"))["type"] == "state"

    def has_note(self):
        return "ryokan" in json.dumps(self.ask(type="notes", botId="jarvis"))


def show(what):
    return systemctl("show", name, "-P", what)


def group():
    return pathlib.Path("/sys/fs/cgroup" + show("ControlGroup"))


def space(before=0):
    keeper = show("MainPID")
    def look():
        found = [int(pid) for pid in (group() / "cgroup.procs").read_text().split() if pid != keeper]
        return found[0] if found and found[0] != before else None
    return wait("the space", look)


def squeeze():
    """Asks the kernel to take back as much of the space's memory as it can, and tells how much of it went to swap."""
    try:
        (group() / "memory.reclaim").write_text("64M")
    except OSError:
        pass  # It couldn't take back that much.
    return int((group() / "memory.swap.current").read_text())


try:
    (work / "bin").mkdir(); (work / "data").mkdir()
    for program in ("divergent-server", "divergent-keeper"):
        shutil.copy2(programs / program, work / "bin")
    text = (here / "divergent-space@.service").read_text()
    # Before the check puts its own in their place.
    check("what a space says doesn't go to the journal", re.findall(r"^StandardOutput=(.*)", text, re.M) == ["null"])
    text = re.sub(r"^Standard(Input|Output|Error)=.*\n", "", text, flags=re.M)
    text = text.replace("/usr/lib/divergent", f"{work}/bin").replace("%S/divergent/%i", f"{work}/data").replace("--manager /run/divergent/manager.sock --id %i", f"--tunnel {work}/tunnel").replace("%i", "check")
    text = text.replace("KillMode=", "Environment=TS_DEBUG_USE_DERP_HTTP=1\nKillMode=")
    text = re.sub(r"^(DynamicUser|User|StateDirectory\w*)=.*\n", "", text, flags=re.M)
    text += f"BindPaths={work}\nStandardInput=file:{work}/in\nStandardOutput=file:{work}/out\nStandardError=journal\n"
    relay = subprocess.Popen([derper, "-dev"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=work)
    (work / "region").write_text(json.dumps({"RegionID": 900, "RegionCode": "loop", "RegionName": "Loopback", "Nodes": [{"Name": "900a", "RegionID": 900, "HostName": "127.0.0.1", "IPv4": "127.0.0.1", "IPv6": "none", "DERPPort": 3340, "STUNPort": 3478}]}))
    run = lambda *command: subprocess.run([str(part) for part in command], check=True, capture_output=True, text=True).stdout.strip()
    server, device = work / "bin/divergent-server", programs / "examples/device"
    run(server, "tunnel", "new", "--region", work / "region", "--to", work / "tunnel")
    run(device, "new", work / "device", "check")
    (work / "first").write_text(run(device, "first", work / "device"))
    run(server, "tunnel", "first", "--tunnel", work / "tunnel", "--entry", work / "first")
    (work / "address").write_text(run(server, "tunnel", "address", "--tunnel", work / "tunnel"))
    units.mkdir(parents=True, exist_ok=True)
    (units / f"{name}.service").write_text(text)
    systemctl("daemon-reload")
    unit = Unit()
    systemctl("start", name)
    check("starts locked", not unit.open())
    check("unlocks with a key", unit.ask(type="unlock", key=key)["ok"] and unit.open())
    unit.ask(type="note-save", botId="jarvis", title="Kyoto", body="Book the ryokan")

    def dial():
        """What a device hears that dials, says hello and leaves."""
        with subprocess.Popen([device, "dial", work / "device", work / "address"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env={**os.environ, "TS_DEBUG_USE_DERP_HTTP": "1"}) as phone:
            phone.stdin.write('{"type":"hello"}\n'); phone.stdin.flush()
            heard = []
            for line in phone.stdout:
                heard.append(json.loads(line).get("type"))
                if heard[-1] in ("state", "locked"):
                    break
            phone.kill()
        return heard
    heard = dial()
    check("a device gets through the tunnel", heard[-1:] == ["state"], " ".join(heard))

    keeper, first = show("MainPID"), space()
    began = time.time(); os.kill(first, 9); space(first)
    check("a crash of the space leaves it unlocked", unit.has_note(), f"answers again after {(time.time() - began) * 1000:.0f} ms")
    before = space(); systemctl("reload", name); space(before)
    check("an update leaves it unlocked, under the same keeper process", unit.has_note() and show("MainPID") == keeper)

    unit.open(); swapped = squeeze()
    check("none of it is swapped when memory is short", swapped == 0, f"{swapped} bytes in swap")
    # The same with swap allowed, to show that the check above can fail.
    systemctl("set-property", "--runtime", name, "MemorySwapMax=infinity"); swapped = squeeze()
    print(f"      (with swap allowed it would be {swapped >> 20} MB)")
    systemctl("set-property", "--runtime", name, "MemorySwapMax=0")
    # Its memory comes back out of swap with a new process.
    before = space(); os.kill(before, 9); space(before); unit.open()

    kills = lambda: int(re.search(r"^oom_kill (\d+)", (group() / "memory.events").read_text(), re.M)[1])
    score = lambda p: int(pathlib.Path(f"/proc/{p}/oom_score_adj").read_text())
    check("the space is what goes first when memory runs out", score(space()) > score(keeper))
    had = kills(); systemctl("set-property", "--runtime", name, "MemoryHigh=infinity", "MemoryMax=8M")
    # It notices when it asks for more, as a new process does at once.
    os.kill(space(), 9)
    wait("the space to run out of memory", lambda: kills() > had)
    systemctl("set-property", "--runtime", name, "MemoryMax=1G", "MemoryHigh=768M")
    check("out of memory, the space is killed and still unlocked", unit.has_note() and show("MainPID") == keeper, f"{kills() - had} killed")

    pid = space()
    status = pathlib.Path(f"/proc/{pid}/status").read_text()
    field = lambda what: re.search(rf"^{what}:\s+(\S+)", status, re.M)[1]
    check("no way to gain rights, and a system call filter", (field("NoNewPrivs"), field("Seccomp"), field("CapBnd"), field("CapEff")) == ("1", "2", "0" * 16, "0" * 16))
    def denied(path):
        try:
            with open(path, "rb") as file:
                file.read(1)
            return False
        except OSError:
            return True
    check("another process of the account can't read the keeper or the space", all(denied(f"/proc/{p}/{f}") for p in (keeper, pid) for f in ("mem", "environ")))
    # What a program under the same settings sees.
    probe = work / "bin/look"
    probe.write_text(f"""#!/bin/sh
exec 2>/dev/null
ls -A {pathlib.Path.home()} | wc -l
touch /usr/x /etc/x /var/x && echo writes
unshare -U true && echo namespaces
kill -0 1 && echo signals
[ -e /dev/sda ] || [ -e /dev/nvme0n1 ] && echo disks
echo end
"""); probe.chmod(0o755)
    look = text.replace(f"{work}/bin/divergent-keeper {work}/bin/divergent-server --data {work}/data", str(probe)).replace(f"StandardOutput=file:{work}/out", f"StandardOutput=file:{work}/data/look").replace("Type=exec", "Type=oneshot").replace("Restart=on-failure", "Restart=no")
    (work / "data/look").touch(); (units / f"{name}-look.service").write_text(look); systemctl("daemon-reload"); systemctl("start", f"{name}-look")
    seen = (work / "data/look").read_text().split()
    check("in the sandbox: no home folders, nothing else to write, no namespaces or disks", seen == ["0", "end"], " ".join(seen))

    locked = unit.ask(type="lock")["ok"] and not unit.open()
    check("locks when asked", locked)
    check("locked, it still answers its devices, first with which server it is", (seen := dial()) == ["roster", "welcome", "locked"], " ".join(seen))
    unit.ask(type="unlock", key=key); systemctl("restart", name)
    check("a restart of the unit locks it", not unit.open())
    check("and nothing was lost", unit.ask(type="unlock", key=key)["ok"] and unit.has_note())
    # Without its keeper the key is gone, so the unit starts over, locked.
    os.kill(int(show("MainPID")), 9); wait("the unit to start again", lambda: show("ActiveState") == "active" and show("MainPID") not in ("0", keeper) and int(show("NRestarts")) == 1, 20)
    check("when the keeper dies, the space goes with it and starts locked", not unit.open())
    usage = int((group() / "memory.current").read_text())
    began = time.time(); systemctl("stop", name)
    check("stops at once", time.time() - began < 3, f"{time.time() - began:.2f} s")
    print(f"      memory of the locked unit: {usage / 1e6:.1f} MB")
    exposure = subprocess.run(["systemd-analyze", "--user", "security", name, "--no-pager"], capture_output=True, text=True).stdout.strip().splitlines()
    print("     ", exposure[-1].strip() if exposure else "")

    # ---- the manager -----------------------------------------------------------------------------------------------
    class Relay(http.server.BaseHTTPRequestHandler):
        """What the manager asks of a relay."""
        keys = []
        def answer(self, body):
            allowed = self.headers["Authorization"] == "Bearer token"
            self.send_response(200 if allowed else 401); self.end_headers(); self.wfile.write(json.dumps(body if allowed else {"error": "no"}).encode())
        def do_GET(self):
            self.answer(json.loads((work / "region").read_text()))
        def do_PUT(self):
            Relay.keys = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["keys"]; self.answer({})
        def log_message(self, *_):
            pass
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Relay); threading.Thread(target=web.serve_forever, daemon=True).start()
    (work / "spaces").mkdir(); (work / "key").write_bytes(b"\x05" * 32)
    socket = work / "manager.sock"
    own = lambda text: re.sub(r"^(DynamicUser|User|StateDirectory\w*|RuntimeDirectory\w*|ImportCredential)=.*\n", "", text, flags=re.M).replace("/usr/lib/divergent", f"{work}/bin") + f"\n[Service]\nBindPaths={work}\nEnvironment=TS_DEBUG_USE_DERP_HTTP=1\n"
    spaces = own((here / "divergent-space@.service").read_text()).replace("%S/divergent/%i", f"{work}/spaces/%i").replace("/run/divergent/manager.sock", str(socket))
    (units / f"{name}-space@.service").write_text(spaces)
    # A user's own systemd is reached below /run/user, which ProtectHome hides.
    manager = own((here / "divergent-manager.service").read_text()).replace("ProtectHome=yes\n", "").replace("%S/divergent-manager", f"{work}/manager").replace("%d/divergent.secrets", f"{work}/key").replace("--launcher systemd", f"--launcher systemd-user --unit {name}-space --socket {socket}")
    (units / f"{name}-manager.service").write_text(manager)
    systemctl("daemon-reload"); systemctl("start", f"{name}-manager")
    wait("the manager's socket", socket.exists)
    asked = subprocess.Popen([server, "setup", "--relay", f"http://127.0.0.1:{web.server_port}", "--name", "Check", "--socket", socket], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    asked.stdin.write("token\n"); asked.stdin.close()
    link = next((line for line in asked.stdout if line.startswith("divergent://")), "")
    check("a server is set up, and its space's unit starts by itself", link != "" and len(Relay.keys) == 3, f"{len(Relay.keys)} keys at the relay")
    environment = {**os.environ, "TS_DEBUG_USE_DERP_HTTP": "1"}
    run(device, "new", work / "phone", "phone")
    joined = subprocess.run([device, "join", work / "phone"], input=link, capture_output=True, text=True, env=environment, timeout=60).stdout
    check("the first device joins with the code", '"joined"' in joined and asked.wait(20) == 0)
    def phone(*lines):
        """What the phone hears that dials, sends these lines and waits for how the space is."""
        with subprocess.Popen([device, "dial", work / "phone", work / "phone/address"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=environment) as dialed:
            dialed.stdin.write("".join(f"{line}\n" for line in (*lines, '{"type":"hello"}'))); dialed.stdin.flush()
            heard = next((kind for kind in (json.loads(line).get("type") for line in dialed.stdout) if kind in ("state", "locked")), "")
            dialed.kill()
        return heard
    check("and unlocks its space", phone("unlock") == "state")
    systemctl("kill", "--signal=KILL", f"{name}-manager")
    check("without its manager a space stays open to its devices", phone() == "state")
    status = lambda: subprocess.run([server, "status", "--socket", socket], capture_output=True, text=True).stdout
    check("a manager that comes back finds it unlocked", "unlocked, 1 devices" in wait("the manager to come back", lambda: (lambda said: said if "unlocked" in said else None)(status()), 20))
    logged = subprocess.run(["journalctl", "--user", "-u", f"{name}-manager", "-u", f"{name}-space@*", "--no-pager", "-o", "cat"], capture_output=True, text=True).stdout
    check("their journal has neither keys nor what is in the space", logged != "" and not any(secret in logged for secret in ("Bearer", "privkey", (work / "phone/space-key").read_text(), '"type"', "Jarvis")))
    exposure = subprocess.run(["systemd-analyze", "--user", "security", f"{name}-manager", "--no-pager"], capture_output=True, text=True).stdout.strip().splitlines()
    print("     ", exposure[-1].strip() if exposure else "")
finally:
    # One at a time: a name systemd doesn't know makes it refuse the others too.
    for made in (name, f"{name}-look", f"{name}-manager", *(line.split()[0] for line in left().splitlines() if f"{name}-space@" in line)):
        systemctl("stop", made, check=False); systemctl("reset-failed", made, check=False)
    for file in (f"{name}.service", f"{name}-look.service", f"{name}-manager.service", f"{name}-space@.service"):
        (units / file).unlink(missing_ok=True)
    if relay:
        relay.kill(); relay.wait()
    systemctl("revert", name, check=False); systemctl("daemon-reload")
    shutil.rmtree(work, ignore_errors=True)
check("nothing is left behind", left() == "", left())
sys.exit(1 if failed else 0)
