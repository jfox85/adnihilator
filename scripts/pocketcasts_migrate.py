#!/usr/bin/env python3
"""Carry Pocket Casts listening history from a podcast's original feed to its
Adnihilator feed.

Pocket Casts treats the two feeds as different podcasts, so subscribing to
the Adnihilator feed starts with nothing played. This copies played episodes
and positions in partly played ones across, matching episodes by title and
date. Positions in ad-stripped episodes move back by the ads cut before them.

Run it on your own computer. It asks for your Pocket Casts password, or reads
a token from PC_TOKEN, and keeps neither.

    # 1. Subscribe to the Adnihilator feed in Pocket Casts, then find both UUIDs
    python scripts/pocketcasts_migrate.py list

    # 2. See what would change (nothing is written)
    python scripts/pocketcasts_migrate.py migrate --old OLD_UUID --new NEW_UUID \\
        --feed https://pods.example.com/feed/TOKEN.xml

    # 3. Write it
    python scripts/pocketcasts_migrate.py migrate ... --apply

Then unsubscribe from the old feed in Pocket Casts yourself.
"""

from __future__ import annotations

import argparse
import getpass
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx

from adnihilator.pocketcasts import (
    STATUS_PLAYED,
    PocketCastsClient,
    PocketCastsError,
    apply_plan,
    plan_migration,
)


def connect() -> PocketCastsClient:
    token = os.environ.get("PC_TOKEN")
    if token:
        return PocketCastsClient(token)
    email = os.environ.get("PC_EMAIL") or input("Pocket Casts email: ").strip()
    password = getpass.getpass("Pocket Casts password (not stored): ")
    return PocketCastsClient.login(email, password)


def fetch_cut_map(feed_url: str) -> list[dict]:
    """Episodes and cut spans for an Adnihilator feed, via the admin API."""
    parts = urlsplit(feed_url)
    match = re.fullmatch(r"/feed/([A-Za-z0-9_-]+)\.xml", parts.path)
    if not match:
        raise SystemExit("--feed should look like https://host/feed/TOKEN.xml")
    base = f"{parts.scheme}://{parts.netloc}"
    user = os.environ.get("ADNIHILATOR_ADMIN_USER", "admin")
    password = os.environ.get("ADNIHILATOR_ADMIN_PASSWORD") or getpass.getpass(
        "Adnihilator admin password (not stored): "
    )
    with httpx.Client(base_url=base, auth=(user, password), timeout=30.0) as http:
        podcasts = http.get("/podcasts")
        podcasts.raise_for_status()
        podcast = next((p for p in podcasts.json() if p.get("feed_token") == match.group(1)), None)
        if podcast is None:
            raise SystemExit("No Adnihilator podcast has that feed token")
        cut_map = http.get(f"/podcasts/{podcast['id']}/cutmap")
        cut_map.raise_for_status()
        return cut_map.json().get("episodes") or []


def cmd_list(client: PocketCastsClient, _args) -> int:
    for podcast in sorted(client.subscriptions(), key=lambda p: (p.get("title") or "").lower()):
        url = podcast.get("url") or ""
        print(f"{podcast.get('uuid')}  {podcast.get('title') or 'Untitled'}  {url}")
    return 0


def _fmt(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def cmd_migrate(client: PocketCastsClient, args) -> int:
    cut_map = fetch_cut_map(args.feed) if args.feed else []
    old_states = client.episode_states(args.old)
    old_episodes = client.podcast_episodes(args.old)
    new_episodes = client.podcast_episodes(args.new)
    new_states = client.episode_states(args.new)

    plan = plan_migration(old_states, old_episodes, new_episodes, new_states, cut_map)
    if not plan:
        print("Nothing played or started on the old feed.")
        return 0

    to_write = [u for u in plan if not u.skip_reason]
    for update in sorted(plan, key=lambda u: u.title.lower()):
        if update.skip_reason:
            line = f"skip   {update.title[:60]:60}  {update.skip_reason}"
        elif update.status == STATUS_PLAYED:
            line = f"played {update.title[:60]:60}"
        else:
            line = (
                f"resume {update.title[:60]:60}  {_fmt(update.old_position)} -> "
                f"{_fmt(update.new_position)} ({update.how})"
            )
        print(line)

    scaled = sum(1 for u in to_write if u.how.startswith("scaled"))
    print(
        f"\n{len(to_write)} to write, {len(plan) - len(to_write)} skipped"
        + (f", {scaled} position(s) estimated from durations" if scaled else "")
    )
    if not args.apply:
        print("Dry run: nothing written. Add --apply to write these.")
        return 0

    written = apply_plan(client, args.new, plan, new_episodes)
    print(f"Wrote {written} episode(s) to Pocket Casts.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List your Pocket Casts podcasts with their UUIDs")
    migrate = sub.add_parser("migrate", help="Copy history from one feed to another")
    migrate.add_argument("--old", required=True, help="UUID of the original feed in Pocket Casts")
    migrate.add_argument("--new", required=True, help="UUID of the Adnihilator feed in Pocket Casts")
    migrate.add_argument(
        "--feed",
        help="The Adnihilator feed URL, so positions in ad-stripped episodes move back by the cut ads",
    )
    migrate.add_argument("--apply", action="store_true", help="Write the changes (default is a dry run)")
    args = parser.parse_args(argv)

    try:
        client = connect()
        if args.command == "list":
            return cmd_list(client, args)
        return cmd_migrate(client, args)
    except PocketCastsError as e:
        print(f"Pocket Casts: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
