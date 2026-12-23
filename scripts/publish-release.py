#!/usr/bin/env python3
"""
Generate manifest.json and publish Valinor Windows + Linux releases to GitHub Releases.

Usage:
  python scripts/publish-release.py --dist dist --tag main-latest --channel main
  python scripts/publish-release.py --dist dist --tag v0.1.0 --channel stable --dry-run
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def find_git() -> str:
    import shutil
    found = shutil.which("git")
    if found:
        return found
    for cand in [
        r"C:\Program Files\Git\cmd\git.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\GitHubDesktop\app-4.0.1\resources\app\git\cmd\git.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\GitHubDesktop\app-4.0.0\resources\app\git\cmd\git.exe"),
    ]:
        if os.path.isfile(cand):
            return cand
    return "git"


def find_gh() -> str:
    import shutil
    plugin_gh = Path.home() / ".gemini" / "config" / "plugins" / "github" / "skills" / "github" / "scripts" / ("gh.cmd" if os.name == "nt" else "gh")
    if plugin_gh.is_file():
        return str(plugin_gh)
    found = shutil.which("gh") or shutil.which("gh.cmd")
    if found:
        return found
    for cand in [
        r"C:\Program Files\GitHub CLI\gh.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\GitHub CLI\gh.exe"),
    ]:
        if os.path.isfile(cand):
            return cand
    return "gh"


def run_cmd(cmd, cwd=None, check=True):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}")
    return res.stdout.strip()


def main():
    ap = argparse.ArgumentParser(description="Publish Valinor GitHub Release & manifest.json")
    ap.add_argument("--dist", default="dist", help="Directory containing built release artifacts")
    ap.add_argument("--repo", default="chaples55/valinor-llm", help="GitHub org/repo")
    ap.add_argument("--tag", default="main-latest", help="Release tag (main-latest for rolling main)")
    ap.add_argument("--channel", default="main", choices=["main", "stable"], help="Release channel")
    ap.add_argument("--notes", default="", help="Release notes summary (auto-generated from git log if empty)")
    ap.add_argument("--commit", default="", help="Git commit SHA (auto-detected if empty)")
    ap.add_argument("--gh", default="", help="Path to gh CLI executable")
    ap.add_argument("--dry-run", action="store_true", help="Generate manifest.json without calling gh release")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    dist_dir = Path(args.dist)
    if not dist_dir.is_absolute():
        dist_dir = repo_root / dist_dir
    dist_dir.mkdir(parents=True, exist_ok=True)

    git_exe = find_git()
    commit = args.commit
    if not commit:
        try:
            commit = run_cmd([git_exe, "rev-parse", "HEAD"], cwd=repo_root)
        except Exception:
            commit = "unknown"
    short_commit = commit[:9] if len(commit) > 9 else commit

    notes = args.notes
    if not notes:
        try:
            notes = run_cmd([git_exe, "log", "-n", "1", "--pretty=format:%s"], cwd=repo_root)
        except Exception:
            notes = f"Valinor {args.channel} build ({short_commit})"

    base_dl = f"https://github.com/{args.repo}/releases/download/{args.tag}"

    payload_map = {
        "win-x64-hip": "valinor-win-x64-hip.zip",
        "linux-x64-hip": "valinor-linux-x64-hip.tar.gz",
    }
    extra_installers = [
        "Valinor-Setup-win-x64.exe",
        "Valinor-Setup-win-x64.exe.sha256",
        "Valinor-Installer-linux-x64.run",
        "Valinor-Installer-linux-x64.run.sha256",
        "valinor-win-x64-hip.zip.sha256",
        "valinor-linux-x64-hip.tar.gz.sha256",
        "install.sh",
    ]

    assets_manifest = {}
    upload_files = []

    for key, fname in payload_map.items():
        p = dist_dir / fname
        if p.is_file():
            sha = sha256_file(p)
            sz = p.stat().st_size
            assets_manifest[key] = {
                "filename": fname,
                "url": f"{base_dl}/{fname}",
                "sha256": sha,
                "size": sz,
            }
            upload_files.append(p)
            print(f"  [payload] {key}: {fname} ({sz / (1024*1024):.1f} MiB) sha256={sha[:12]}...")

    for fname in extra_installers:
        p = dist_dir / fname
        if p.is_file():
            upload_files.append(p)
            print(f"  [extra]   {fname} ({p.stat().st_size / (1024*1024):.1f} MiB)")

    if not assets_manifest:
        print("ERROR: No platform payloads (valinor-win-x64-hip.zip / valinor-linux-x64-hip.tar.gz) found in", dist_dir, file=sys.stderr)
        return 1

    built_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "schema": 1,
        "channel": args.channel,
        "tag": args.tag,
        "commit": commit,
        "short_commit": short_commit,
        "built_at": built_at,
        "notes": notes,
        "assets": assets_manifest,
    }
    manifest_path = dist_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    upload_files.append(manifest_path)
    print(f"==> Wrote {manifest_path}")

    release_title = f"Valinor ({args.channel} - {short_commit})"
    release_body = (
        f"### Valinor Build `{short_commit}` ({args.channel})\n\n"
        f"- **GPU Support:** AMD RDNA2 + RDNA3 + RDNA4 (`gfx10-3-generic`, `gfx11-generic`, `gfx12-generic`)\n"
        f"- **Changes:** {notes}\n"
        f"- **Self-Updating:** Installed Valinor Launcher apps automatically detect and pull updates from `{args.tag}`.\n\n"
        f"#### Quick Install\n"
        f"- **Windows:** Run `Valinor-Setup-win-x64.exe` (per-user install, no admin required for updates)\n"
        f"- **Linux:** Run `chmod +x Valinor-Installer-linux-x64.run && ./Valinor-Installer-linux-x64.run` (or `curl -fsSL {base_dl}/install.sh | bash`)\n"
    )
    notes_file = dist_dir / "RELEASE_NOTES.md"
    notes_file.write_text(release_body, encoding="utf-8")

    if args.dry_run:
        print("==> --dry-run enabled; skipping gh release upload.")
        print(json.dumps(manifest, indent=2))
        return 0

    gh_exe = args.gh or find_gh()
    # Use --notes-file (never inline multi-line --notes) so Windows .cmd wrappers cannot truncate args on newlines/pipes
    check = subprocess.run([gh_exe, "release", "view", args.tag, "--repo", args.repo], capture_output=True)
    if check.returncode == 0:
        print(f"==> Updating existing GitHub Release {args.tag} on {args.repo}...")
        run_cmd([gh_exe, "release", "edit", args.tag, "--repo", args.repo,
                 "--title", release_title, "--notes-file", str(notes_file),
                 "--target", commit] + (["--prerelease"] if args.channel == "main" else []))
        run_cmd([gh_exe, "release", "upload", args.tag, "--repo", args.repo, "--clobber"] + [str(f) for f in upload_files])
    else:
        print(f"==> Creating GitHub Release {args.tag} on {args.repo}...")
        cmd = [gh_exe, "release", "create", args.tag, "--repo", args.repo,
               "--title", release_title, "--notes-file", str(notes_file),
               "--target", commit]
        if args.channel == "main":
            cmd.append("--prerelease")
        cmd += [str(f) for f in upload_files]
        run_cmd(cmd)

    print(f"==> Published {args.tag} successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
