#!/usr/bin/env python3
"""Plan, run or rescore held-scene setting switches. Requires Python 3.11+."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import time
import tomllib

# --scene supplies the launcher's scripted menu confirmation and a finite fallback exit.
# Suppress spawns while streaming the destination. Removing existing
# pedestrians and traffic during loading can crash the title before the hold.
SCENE = """population off
go busydowntown -652.87 -182.82 2.39 90
clock 12:00
weather am_sunny
player hide
wait 4
freeze on
wait {hold}
"""
HOLD_SECONDS = 1500
RESTART = {"display.hdr", "display.window_system"}
LOW_MINIMUM = {"low_1_fps": 100, "low_0_1_fps": 1000}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def settings(values):
    for key, value in values.items():
        require(re.fullmatch(r"(display|graphics)\.[a-z0-9_]+", key), f"invalid setting {key}")
        require(number(value) or type(value) is bool or
                (isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.-]+", value)),
                f"invalid value for {key}")
    return values


def state_key(values):
    return json.dumps(values, sort_keys=True)


def plan(config, only=None):
    config.setdefault("launch_settle_seconds", config["settle_seconds"])
    for key in ("seconds", "settle_seconds", "launch_settle_seconds", "references"):
        require(type(config[key]) is int and config[key] > 0, f"invalid {key}")
    require(config["seconds"] <= 300, "measurement exceeds 300 seconds")
    require(config["references"] >= 2, "need at least two independent launches per state")
    for key in ("fps_margin_pct", "vram_margin_mib"):
        require(number(config[key]) and config[key] >= 0, f"invalid {key}")
    require(type(config.get("live", False)) is bool, "invalid live")
    timing = dict(seconds=config["seconds"], settle_seconds=config["settle_seconds"],
                  flags=["--live"] if config.get("live") else [])
    # The first window also waits for streaming to finish after the scene is reached.
    first = {True: dict(settle_seconds=config["launch_settle_seconds"]), False: {}}
    chosen, windows, seen = [], {}, set()
    for seq in config["sequence"]:
        name, keys = seq["name"], seq["keys"]
        require(name not in seen and name and name != "reference",
                f"duplicate, reserved or missing sequence name {name}")
        seen.add(name)
        if only and only != name:
            continue
        require(isinstance(keys, list) and keys and len(keys) == len(set(keys)),
                f"{name}: duplicate or missing keys")
        require(all(isinstance(values, list) for values in seq["states"]), f"{name}: expected state rows")
        states = [settings(dict(zip(keys, values, strict=True))) for values in seq["states"]]
        require(len(states) >= 2 and len({json.dumps(s) for s in states}) == len(states),
                f"{name}: need distinct states")
        fixed = settings(config.get("defaults", {}) | seq.get("fixed", {}))
        restart = bool(RESTART.intersection(keys))
        order = seq.get("order", [0, 1, 0, 1])
        require(not restart or "order" not in seq, f"{name}: restart only")
        if restart:
            order = []
        else:
            require(order and order[0] == 0 and set(order) == set(range(len(states))) and
                    all(type(i) is int for i in order), f"{name}: invalid state order")
            require(all(a != b for a, b in zip(order, order[1:])), f"{name}: consecutive identical states")
            require(config["launch_settle_seconds"] + len(order) * (config["seconds"] + config["settle_seconds"] + 20)
                    < HOLD_SECONDS - 30,
                    f"{name}: sequence exceeds scene hold")
        # A live process slows and fills its pools with play time alone, so each
        # state is sampled by clean launches at the windows the switches reach it.
        # Sequences that share a state share its launches.
        # A launch sits through every window up to the last one its state is switched to.
        for i, state in enumerate(states):
            key = state_key(fixed | state)
            last = max((step + 1 for step, at in enumerate(order) if at == i), default=0)
            windows[key] = max(windows.get(key, 0), last)
        chosen.append((name, fixed, states, order, restart))
    require(chosen, "no matching sequence")
    runs, launched = [], set()
    for name, fixed, states, order, restart in chosen:
        if order:
            run = []
            for step, i in enumerate(order):
                changed = {} if not step else {
                    k: v for k, v in states[i].items() if v != states[order[step - 1]][k]
                }
                run.append(dict(sequence=name, run=len(runs), step=step, state=i,
                                settings=fixed | states[i], changed=changed,
                                role="switch" if step else "launch", **(timing | first[not step])))
            runs.append(run)
        for i, state in enumerate(states):
            key = state_key(fixed | state)
            if key in launched:
                continue
            launched.add(key)
            for _ in range(config["references"]):
                runs.append([dict(sequence=name if restart else "reference", run=len(runs), step=step,
                                  state=i if restart else None, settings=fixed | state, changed={},
                                  role="restart" if restart else "reference", **(timing | first[not step]))
                             for step in range(windows[key] or 1)])
    return runs


def validate(sample):
    measure, memory = sample["measure"], sample["memory"]
    seconds = sample["plan"]["seconds"]
    require(measure["source"] == "base_presents" and measure["duration_ns"] == seconds * 10**9,
            "incorrect measurement source or duration")
    fps = measure["mean_fps"]
    require(number(fps) and fps > 0, "invalid mean_fps")
    for key in ("frames", "vram_bytes"):
        require(type(measure[key]) is int and measure[key] > 0, f"invalid {key}")
    for key, minimum in LOW_MINIMUM.items():
        if measure[key] is None and measure["frames"] < minimum:
            continue
        require(number(measure[key]) and measure[key] > 0, f"invalid {key}")
    # Mean FPS omits the edges of the window and intervals across failed presents.
    covered = measure["frames"] / fps
    require(0.95 * seconds <= covered <= seconds + 1e-6,
            f"inconclusive measurement: {covered:.3f} of {seconds} seconds covered")
    require(isinstance(memory["kinds"], list) and memory["kinds"] and
            type(memory["render_targets"]) is int and memory["render_targets"] >= 0 and
            type(memory["pager"]["card_bytes"]) is int and memory["pager"]["card_bytes"] >= 0,
            "missing memory counters")


def table(config, runs, records):
    """Score each live window against clean launches of its state at that window.

    Records may stop early: a window whose launches have not all run stays pending."""
    rows, refs = [], {}
    steps = [step for run in runs for step in run]
    expected = {}
    for step in steps:
        if step["role"] == "reference":
            at = state_key(step["settings"]), step["step"]
            expected[at] = expected.get(at, 0) + 1
    for step, record in zip(steps, records):
        require(record["plan"] == step, "sample order or settings differ from the plan")
        row = dict(version=2, **step, measure=None, memory=None, status=step["role"],
                   reference_runs=[], fps_reference=None, fps_min=None, fps_max=None,
                   vram_reference_bytes=None, fps_delta_pct=None, vram_delta_bytes=None,
                   pager_reference_bytes=None, pager_delta_bytes=None,
                   failures=[], within=[], notes=[], pager_step_bytes=None, fps_launch_pct=None,
                   fps_margin_pct=config["fps_margin_pct"], vram_margin_mib=config["vram_margin_mib"])
        rows.append(row)
        if "unavailable" in record:
            require(step["role"] == "switch", "missing warm reference")
            row.update(status="unavailable", failures=[record["unavailable"]])
            continue
        validate(record)
        row.update(measure=record["measure"], memory=record["memory"])
        if step["role"] == "reference":
            refs.setdefault((state_key(step["settings"]), step["step"]), []).append(row)
    margin = config["vram_margin_mib"] * 1024**2
    # Within one process, which no difference between launches can touch: streamed
    # textures taken off the card across a switch, and a return to the launch state
    # that is slower than this launch was, beyond what clean launches lose by then.
    launched = {}
    for row in rows:
        if row["role"] == "launch" and row["measure"]:
            launched[row["run"]] = row
    for before, row in zip(rows, rows[1:]):
        first = launched.get(row["run"])
        if row["role"] != "switch" or not row["measure"] or not first:
            continue
        if before["run"] == row["run"] and before["measure"]:
            step = row["memory"]["pager"]["card_bytes"] - before["memory"]["pager"]["card_bytes"]
            row["pager_step_bytes"] = step
            held = first["memory"]["pager"]["card_bytes"]
            # A step that only gives back what an earlier one added is no loss.
            if step < -margin and row["memory"]["pager"]["card_bytes"] < held - margin:
                row["within"].append("pager_lost")
        if row["state"] == first["state"]:
            key = state_key(row["settings"])
            starts = {ref["run"]: ref["measure"]["mean_fps"] for ref in refs.get((key, 0), [])}
            drift = [ref["measure"]["mean_fps"] / starts[ref["run"]]
                     for ref in refs.get((key, row["step"]), []) if ref["run"] in starts]
            kept = row["measure"]["mean_fps"] / first["measure"]["mean_fps"] / (median(drift) if drift else 1)
            row["fps_launch_pct"] = 100 * (kept - 1)
            if row["fps_launch_pct"] < -config["fps_margin_pct"]:
                row["within"].append("fps_below_launch")
    for row in rows:
        if row["status"] not in ("launch", "switch"):
            continue
        at = state_key(row["settings"]), row["step"]
        group = refs.get(at, [])
        if not group or len(group) < expected.get(at, 0):
            row["status"] = "fail" if row["within"] else "pending"
            continue
        rates = [ref["measure"]["mean_fps"] for ref in group]
        center = median(rates)
        vram = median(ref["measure"]["vram_bytes"] for ref in group)
        fps = row["measure"]["mean_fps"]
        delta = row["measure"]["vram_bytes"] - vram
        pager = median(ref["memory"]["pager"]["card_bytes"] for ref in group)
        held = row["memory"]["pager"]["card_bytes"] - pager
        row.update(pager_reference_bytes=pager, pager_delta_bytes=held)
        row.update(reference_runs=[ref["run"] for ref in group], fps_reference=center,
                   fps_min=min(rates), fps_max=max(rates), vram_reference_bytes=vram,
                   fps_delta_pct=100 * (fps - center) / center, vram_delta_bytes=delta)
        if row["fps_delta_pct"] < -config["fps_margin_pct"]:
            row["failures"].append("fps_below")
        elif row["fps_delta_pct"] > config["fps_margin_pct"]:
            row["notes"].append("fps_above")
        if abs(delta) > margin:
            row["failures"].append("vram_above" if delta > 0 else "vram_below")
        # Streamed textures the pager took off the card read from RAM for the rest of the
        # run: the usual way a change costs frame rate. Named apart so a slow window says why.
        if held < -margin:
            row["failures"].append("pager_below")
        if 100 * (max(rates) - min(rates)) / center > config["fps_margin_pct"]:
            row["notes"].append("references_apart")
        row["status"] = (("fail" if row["failures"] or row["within"] else "pass")
                         if row["role"] == "switch" else "control")
    # The launch window is itself a clean launch. When it misses, this process
    # differs from the others before any switch, and its windows say nothing.
    off = {row["run"] for row in rows if row["status"] == "control" and row["failures"]}
    for row in rows:
        if row["run"] in off and row["status"] in ("pass", "fail"):
            row.update(status="fail" if row["within"] else "inconclusive",
                       notes=row["notes"] + row["failures"], failures=[])
    return rows


def emit(file, value):
    print(json.dumps(value, sort_keys=True, allow_nan=False), file=file, flush=True)


def joystick():
    for event in sorted(Path("/sys/class/input").glob("event*")):
        node = Path("/dev/input") / event.name
        data = Path("/run/udev/data") / ("c" + (event / "dev").read_text().strip())
        if node.is_char_device() and os.access(node, os.R_OK) and data.is_file():
            flags = data.read_text().splitlines()
            if "E:ID_INPUT_JOYSTICK=1" in flags and "E:ID_INPUT_KEYBOARD=1" not in flags:
                return ["--dev-bind", node, node, "--ro-bind", data, data]
    return []


def wait_for_hold(process, log, socket):
    deadline = time.monotonic() + 480
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"title exited before hold ({process.returncode})")
        if socket.is_socket() and log.is_file():
            text = log.read_text(errors="replace")
            if ("script scene: the world is up" in text and "script scene: freeze true" in text
                    and "world hold: freeze changed" in text and "script scene: done" not in text):
                return
        time.sleep(0.5)
    raise RuntimeError("timed out waiting for the held world and console")


class RefusedSwitch(Exception):
    """The title rejected the requested setting before application."""


def collect(run, command, pause):
    blocked = None
    for step in run:
        if blocked:
            yield dict(plan=step, unavailable="earlier switch did not apply")
            continue
        if step["changed"]:
            pairs = [f"{k}={v if isinstance(v, str) else json.dumps(v)}"
                     for k, v in step["changed"].items()]
            try:
                reply = command("set", *pairs, "--confirm", *step["flags"])
            except RefusedSwitch as error:
                blocked = str(error)
                yield dict(plan=step, unavailable=blocked)
                continue
            require(reply["saved"] is True, "switch not saved")
            if reply["next_launch"]:
                blocked = "requires restart: " + ", ".join(reply["next_launch"])
        if not blocked:
            pause(step["settle_seconds"])
            # The window system has no live getter. Verify all other requested keys.
            want = {k: v for k, v in step["settings"].items() if k != "display.window_system"}
            if want and command("get", *want) != want:
                require(step["step"], "launch settings do not match the reference")
                blocked = "live values differ"
        if blocked:
            yield dict(plan=step, unavailable=blocked)
            continue
        record = dict(plan=step, measure=command("measure", str(step["seconds"])),
                      memory=command("memory"))
        validate(record)
        yield record


def verify_launch(settings, text):
    if "display.hdr" in settings:
        modes = re.findall(r"HDR mode: (enabled|disabled)", text)
        require(modes and (modes[-1] == "enabled") == settings["display.hdr"],
                "requested HDR mode was not active")
    if "display.window_system" in settings:
        backends = re.findall(r'title window created backend="([^"]+)"', text)
        require(backends and backends[-1] == settings["display.window_system"],
                "requested window system was not active")


def verify_close(status, record):
    # Only an intentional early close interrupts the hold with a clean title exit.
    require(status == 15 and record["exit_code"] == 0 and record["outcome"] == "exited"
            and record["scene"]["result"] == "unfinished", "unconfirmed scene close")


def reserve_session():
    state = Path(os.environ.get("XDG_STATE_HOME", ""))
    if not state.is_absolute():
        state = Path.home() / ".local/state"
    lock = state / "PengVIn/run.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    held = lock.open("ab")
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        held.close()
        raise
    return held


def seed_saves(source, data):
    # A new profile without a save can stop at first-run prompts before the route.
    # Never carry instance locks, crash logs or temp files into the next launch.
    copied = False
    for title in source.iterdir():
        if not re.fullmatch("[0-9A-Fa-f]{8}", title.name):
            continue
        saves = title / "saves"
        if not saves.is_dir() or not any(saves.iterdir()):
            continue
        require(not title.is_symlink() and not saves.is_symlink() and
                not any(p.is_symlink() for p in saves.rglob("*")), "expected a standalone save tree")
        shutil.copytree(saves, data / "PengVIn/saves" / title.name / "saves")
        copied = True
    require(copied, "expected a saves directory containing TITLE_ID/saves")


def close_session(proc, socket, command, work):
    # An early exit is already an error. Keep its original cause and code
    # instead of replacing it with a second error about a missing console.
    try:
        requested = proc.poll() is None and socket.is_socket()
        if requested:
            command("quit")
    finally:
        try:
            status = proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            (work / "status").write_text(f"still running: launcher pid {proc.pid}\n")
            raise
        (work / "status").write_text(f"{status}\n")
    return status if requested else None


def launch(args, run, records, pad):
    root = args.output
    work = root / str(run[0]["run"])
    work.mkdir()
    env = dict(os.environ, XDG_STATE_HOME=str(work), XDG_CONFIG_HOME=str(work / "config"),
               XDG_CACHE_HOME=str(root / "cache"), XDG_DATA_HOME=str(work / "data"),
               TMPDIR=str(work / "tmp"))
    for name in ("config", "data", "tmp", "logs", "shots"):
        (work / name).mkdir()
    seed_saves(args.saves, work / "data")
    socket = work / "PengVIn/console/commands.sock"
    require(len(os.fsencode(socket)) < 108, "output path too long for a Unix socket")
    # CLI --set pins a value against live edits. Seed each launch in a fresh
    # profile instead, so the title can save without changing later references.
    profile = "[profile.switches]\n" + "".join(
        f"{k} = {json.dumps(v)}\n" for k, v in run[0]["settings"].items())
    (work / "config.toml").write_text(profile)
    (work / "before.toml").write_text(profile)
    (work / "scene.txt").write_text(SCENE.format(hold=HOLD_SECONDS))
    cmd = ["bwrap", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
           "--dev-bind", "/dev/dri", "/dev/dri", "--tmpfs", "/run/udev", *pad,
           "--bind", root, root, "--ro-bind", args.game, args.game, "--chdir", work,
           args.pengvin, "run", "--config", work / "config.toml", "--profile", "switches",
           "--game", args.game, "--scene", work / "scene.txt", "--precompile", "first",
           "--set", "dev.console_socket=true", "--set", "input.keyboard_mouse=false",
           "--set", "title.achievement_popups=false", "--set", "audio.mute=true", "--set", f"paths.deps={args.deps}",
           "--set", f"paths.logs={work / 'logs'}", "--set", f"dev.script.shots={work / 'shots'}",
           "--json"]
    (work / "argv.json").write_text(json.dumps(list(map(str, cmd))))
    with (work / "events.jsonl").open("x") as out, (work / "stderr").open("x") as err, \
            (work / "console.jsonl").open("x") as trace:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL)

        def command(*words):
            require(proc.poll() is None and socket.is_socket(), "lost private title console")
            cli = subprocess.run([args.pengvin, "console", "--json", *words], cwd=work, env=env,
                                 capture_output=True, text=True, stdin=subprocess.DEVNULL)
            emit(trace, dict(at_ns=time.monotonic_ns(), command=words, status=cli.returncode,
                             out=cli.stdout, err=cli.stderr))
            reply = json.loads(cli.stdout)
            require(reply["version"] == 1, "unexpected console protocol version")
            if words[0] == "set" and reply["ok"] is False:
                if reply["error"]["code"] in ("invalid_value", "pinned", "unknown_setting"):
                    raise RefusedSwitch(reply["error"]["code"])
            require(cli.returncode == 0 and reply["ok"] is True,
                    f"{words[0]} failed: {reply.get('error')}")
            return reply["result"]

        try:
            wait_for_hold(proc, work / "logs/last.log", socket)
            verify_launch(run[0]["settings"], (work / "logs/last.log").read_text(errors="replace"))
            aliases = {c.get("alias") for c in command("list")["commands"]}
            require({"get", "set", "measure", "memory", "quit"} <= aliases,
                    "missing console commands for switch measurements")
            samples = []
            with (work / "pending.jsonl").open("x") as pending:
                for record in collect(run, command, time.sleep):
                    emit(pending, record)
                    samples.append(record)
        finally:
            status = close_session(proc, socket, command, work)
        verify_close(status, json.loads((work / "logs/last.json").read_text()))
        for sample in samples:
            emit(records, sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", type=Path)
    parser.add_argument("--only", help="select a sequence by name")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path, help="rescore samples.jsonl offline")
    mode.add_argument("--launch", action="store_true", help="run new titles with bwrap and accept set alerts")
    for name in ("pengvin", "output", "game", "deps"):
        parser.add_argument("--" + name, type=Path, help="required with --launch")
    parser.add_argument("--saves", type=Path, help="copy this save root into each test profile (required with --launch)")
    args = parser.parse_args()
    source = args.sequences.read_text()
    config = tomllib.loads(source)
    runs = plan(config, args.only)
    if args.launch:
        for key in ("pengvin", "output", "game", "deps", "saves"):
            path = getattr(args, key)
            require(path is not None, f"--launch requires --{key}")
            setattr(args, key, path.absolute() if key == "output" else path.resolve(strict=True))
        root = args.output
        require(root.resolve() == root and not root.is_relative_to(Path(__file__).resolve().parents[1])
                and not root.is_relative_to(args.saves) and not root.is_relative_to(args.game),
                "choose a new path outside the repo, saves and title")
        root.mkdir(mode=0o700)
        (root / "cache").mkdir()
        (root / "sequences.toml").write_text(source)
        with args.pengvin.open("rb") as binary:
            (root / "sha256").write_text(hashlib.file_digest(binary, "sha256").hexdigest())
        pad = joystick()
        args.replay = root / "samples.jsonl"
        with reserve_session(), args.replay.open("x") as records:
            for run in runs:
                launch(args, run, records, pad)
                # Rewritten after every launch, so an interrupted batch leaves its table.
                with args.replay.open() as done, (root / "table.jsonl").open("w") as result:
                    for row in table(config, runs, map(json.loads, done)):
                        emit(result, row)
    if not args.replay:
        for run in runs:
            for step in run:
                emit(sys.stdout, step)
        return 0
    with args.replay.open() as records:
        rows = table(config, runs, map(json.loads, records))
    for row in rows:
        emit(sys.stdout, row)
    return int(any(row["status"] in ("fail", "unavailable", "inconclusive") for row in rows))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, IndexError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as e:
        sys.exit(f"console switches: {e}")
