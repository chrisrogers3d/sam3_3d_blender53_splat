"""Build the release ZIP of the add-on: dist/splat_sam3_seg-<version>.zip

    python scripts/build_release.py              # from the last commit (HEAD)
    python scripts/build_release.py v0.5.0       # from a tag, branch or commit
    python scripts/build_release.py --worktree   # from the files on disk, for testing

The ZIP holds one top-level folder, splat_sam3_seg, with the add-on's Python files and the
user documentation. Working notes (docs/), experiments (extras/) and this script are left
out. The version comes from bl_info in __init__.py. Needs only Python 3 and git.
"""
import argparse
import ast
import os
import subprocess
import sys
import time
import zipfile

PACKAGE = "splat_sam3_seg"
DOCS = ("LICENSE", "README.md", "INSTALL.md", "HEADLESS.md")      # user documentation shipped with the add-on
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git(*args, text=True):
    return subprocess.check_output(("git",) + args, cwd=ROOT, text=text)


def tracked(ref):
    """Top-level files tracked by git, at ref or in the index."""
    out = git("ls-tree", "--name-only", ref) if ref else git("ls-files")
    return [f for f in out.splitlines() if f and "/" not in f]


def read(name, ref):
    if ref:
        return git("show", "%s:%s" % (ref, name), text=False)
    with open(os.path.join(ROOT, name), "rb") as fh:
        return fh.read().replace(b"\r\n", b"\n")                    # same line endings as a commit


def version(init_source):
    for node in ast.parse(init_source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "bl_info" for t in node.targets):
            return ".".join(str(v) for v in ast.literal_eval(node.value)["version"])
    raise SystemExit("bl_info not found in __init__.py")


def main():
    ap = argparse.ArgumentParser(description="Build the release ZIP of the add-on.")
    ap.add_argument("ref", nargs="?", default="HEAD", help="tag, branch or commit to build from (default HEAD)")
    ap.add_argument("--worktree", action="store_true",
                    help="build from the files on disk, including changes that are not committed")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "dist"), help="folder for the ZIP (default dist/)")
    args = ap.parse_args()
    ref = None if args.worktree else args.ref

    names = tracked(ref)
    files = sorted(f for f in names if f.endswith(".py")) + list(DOCS)
    missing = [f for f in files if f not in names]
    if missing:
        raise SystemExit("Not tracked by git%s: %s" % (" at " + ref if ref else "", ", ".join(missing)))
    if ref and git("status", "--porcelain", "--untracked-files=no").strip():
        print("Note: the working tree has changes that are not committed. They are not in this ZIP.")

    ver = version(read("__init__.py", ref).decode("utf-8"))
    stamp = time.gmtime(int(git("log", "-1", "--format=%ct", ref).strip())) if ref else time.gmtime()
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "%s-%s.zip" % (PACKAGE, ver))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            info = zipfile.ZipInfo("%s/%s" % (PACKAGE, f), date_time=stamp[:6])
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, read(f, ref))

    with zipfile.ZipFile(out) as z:
        for i in z.infolist():
            print("%9d  %s" % (i.file_size, i.filename))
    source = "files on disk" if ref is None else "%s (%s)" % (ref, git("rev-parse", "--short", ref).strip())
    print("%s: version %s, %d files, %s bytes, from %s"
          % (out, ver, len(files), format(os.path.getsize(out), ","), source))
    return 0


if __name__ == "__main__":
    sys.exit(main())
