#!/usr/bin/env python3
"""Which CI jobs a pull request needs, from the files it changes.

A package is tested when one of its own files changes, or one of a workspace package it depends on
(normal, build or dev), however indirectly. Anything outside every package, such as Cargo.lock,
config/, assets/ or this workflow, tests everything: tests read those files in ways a path can't
tell. Scheduled runs on main always test everything, so a dependency this misses shows up there.

Usage: ci-plan.py CHANGED_FILES_LIST
Prints `key=value` lines for $GITHUB_OUTPUT:
  shader     true when the translator job runs (pengvin-shader)
  gpu        true when the lavapipe job runs (pengvin-gpu, pengvin-vk)
  workspace  cargo arguments selecting the workspace job's packages; empty skips the job
"""

import json
import subprocess
import sys

# Outside every package, changing these tests nothing: no build or test reads them.
IGNORED_PREFIXES = ("docs/",)
IGNORED_SUFFIXES = (".md",)

# Packages with jobs of their own.
OWN_JOBS = ("pengvin-shader", "pengvin-gpu", "pengvin-vk")

# Files a package compiles in from outside its own folder and its dependencies' folders
# (include_bytes!, include_str!, #[path]). Files outside every package already test everything.
READS = {
    "pengvin-win32": ("crates/pengvin-gui/assets/",),
    "pengvin": ("mods/spotify-radio/mod.toml", "crates/pengvin-nvml/src/lib.rs", "apps/pengvin-priority/signed/"),
}


def packages():
    metadata = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    root = metadata["workspace_root"].rstrip("/") + "/"
    folders = {}
    depends_on = {}
    for package in metadata["packages"]:
        manifest = package["manifest_path"]
        folders[package["name"]] = manifest[len(root) : -len("Cargo.toml")]
        depends_on[package["name"]] = {d["name"] for d in package["dependencies"] if d.get("path")}
    return folders, depends_on


def owner(path, folders):
    """The package whose folder holds `path`, the innermost one when packages nest."""
    best = None
    for name, folder in folders.items():
        if path.startswith(folder) and (best is None or len(folder) > len(folders[best])):
            best = name
    return best


def plan(changed, folders, depends_on):
    """The packages to test, or None to test everything."""
    touched = set()
    for path in changed:
        name = owner(path, folders)
        if name is None:
            if path.startswith(IGNORED_PREFIXES) or path.endswith(IGNORED_SUFFIXES):
                continue
            return None
        touched.add(name)
        touched.update(reader for reader, reads in READS.items() if path.startswith(reads))

    tested = set(touched)
    grew = True
    while grew:
        grew = False
        for name, deps in depends_on.items():
            if name not in tested and deps & tested:
                tested.add(name)
                grew = True
    return tested


def main():
    with open(sys.argv[1]) as listing:
        changed = [line.strip() for line in listing if line.strip()]
    folders, depends_on = packages()
    unknown = [name for name in READS if name not in folders]
    if unknown:
        sys.exit(f"ci-plan.py: READS names packages that are gone: {', '.join(unknown)}")

    tested = plan(changed, folders, depends_on)
    if tested is None:
        print("shader=true")
        print("gpu=true")
        print("workspace=--workspace " + " ".join(f"--exclude {name}" for name in OWN_JOBS))
        print("Testing everything: a changed file is outside every package.", file=sys.stderr)
        return

    print(f"shader={str('pengvin-shader' in tested).lower()}")
    print(f"gpu={str(bool(tested & {'pengvin-gpu', 'pengvin-vk'})).lower()}")
    rest = sorted(tested - set(OWN_JOBS))
    print("workspace=" + " ".join(f"-p {name}" for name in rest))
    print(f"Testing: {', '.join(sorted(tested)) or 'nothing'}", file=sys.stderr)


if __name__ == "__main__":
    main()
