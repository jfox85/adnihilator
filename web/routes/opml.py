"""OPML import/export routes."""

import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from io import BytesIO
from urllib.parse import urlsplit, urlunsplit

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from ..auth import verify_admin
from ..dependencies import get_db
from ..models import FeedMode, Podcast


router = APIRouter(prefix="/opml", tags=["opml"])


def parse_opml(content: bytes) -> list[dict]:
    """Parse OPML file and extract podcast feed URLs.

    Args:
        content: Raw OPML file content

    Returns:
        List of dicts with 'url' and 'title' keys

    Raises:
        ValueError: If OPML is malformed
    """
    try:
        root = ET.fromstring(content)
    except ET.ParseError as e:
        raise ValueError(f"Invalid XML: {e}")

    feeds = []

    # OPML structure: opml > body > outline (possibly nested)
    body = root.find("body")
    if body is None:
        raise ValueError("OPML missing <body> element")

    def extract_outlines(element):
        """Recursively extract feed outlines."""
        for outline in element.findall("outline"):
            # Check for xmlUrl attribute (indicates a feed)
            xml_url = outline.get("xmlUrl") or outline.get("xmlurl")
            if xml_url:
                feeds.append({
                    "url": xml_url,
                    "title": outline.get("title") or outline.get("text") or "",
                })
            # Recurse into nested outlines (folders)
            extract_outlines(outline)

    extract_outlines(body)
    return feeds


def generate_opml(podcasts: list[Podcast], base_url: str) -> bytes:
    """Generate OPML file with clean feed URLs.

    Args:
        podcasts: List of Podcast objects
        base_url: Base URL for generating feed URLs

    Returns:
        OPML file content as bytes
    """
    opml = ET.Element("opml", version="2.0")

    # Head section
    head = ET.SubElement(opml, "head")
    ET.SubElement(head, "title").text = "AdNihilator - Ad-Free Podcast Feeds"
    ET.SubElement(head, "dateCreated").text = datetime.utcnow().strftime(
        "%a, %d %b %Y %H:%M:%S +0000"
    )

    # Body section
    body = ET.SubElement(opml, "body")

    for podcast in podcasts:
        feed_url = f"{base_url}/feed/{podcast.feed_token}.xml"
        ET.SubElement(
            body,
            "outline",
            type="rss",
            text=podcast.title or "Untitled",
            title=podcast.title or "Untitled",
            xmlUrl=feed_url,
            htmlUrl=podcast.source_rss_url,
        )

    # Generate XML with declaration
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(
        opml, encoding="unicode"
    ).encode("utf-8")


@router.post("/import")
async def import_opml(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Import podcasts from an OPML file.

    Parses the uploaded OPML file and adds any new podcast feeds.
    Existing feeds (by URL) are skipped.

    Returns:
        Summary of imported and skipped feeds
    """
    if not file.filename or not file.filename.lower().endswith((".opml", ".xml")):
        raise HTTPException(
            status_code=400,
            detail="File must be an OPML file (.opml or .xml)",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        feeds = parse_opml(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not feeds:
        raise HTTPException(status_code=400, detail="No feeds found in OPML file")

    # Get existing feed URLs
    existing_urls = {p.source_rss_url for p in db.query(Podcast.source_rss_url).all()}

    imported = []
    skipped = []

    for feed in feeds:
        url = feed["url"]
        if url in existing_urls:
            skipped.append({"url": url, "title": feed["title"], "reason": "already exists"})
            continue

        # Add new podcast with title from OPML (will be updated on sync)
        podcast = Podcast(source_rss_url=url, title=feed["title"] or None)
        db.add(podcast)
        db.commit()

        imported.append({
            "url": url,
            "title": feed["title"] or "Untitled",
            "id": podcast.id,
        })

        existing_urls.add(url)

    return {
        "imported": len(imported),
        "skipped": len(skipped),
        "feeds": {
            "imported": imported,
            "skipped": skipped,
        },
    }


@router.get("/export")
async def export_opml(
    request: Request,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Export all podcast feeds as an OPML file.

    Generates an OPML file with the ad-free feed URLs for all podcasts.
    This file can be imported into podcast apps to subscribe to the clean feeds.
    """
    podcasts = db.query(Podcast).order_by(Podcast.title).all()

    # Get base URL from request
    base_url = str(request.base_url).rstrip("/")

    opml_content = generate_opml(podcasts, base_url)

    return Response(
        content=opml_content,
        media_type="application/xml",
        headers={
            "Content-Disposition": 'attachment; filename="adnihilator-feeds.opml"',
        },
    )


MAX_OPML_BYTES = 2 * 1024 * 1024
_FEED_PATH = re.compile(r"^/feed/([A-Za-z0-9_-]+)\.xml$")


def normalize_feed_url(url: str) -> str:
    """Comparable form of a feed URL.

    Ignores http versus https, host case, a leading www., a default port and a
    trailing slash, which feed lists often disagree on. Keeps the query, since
    some private feeds put their key there.
    """
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip()
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = parts.port if parts.port not in (None, 80, 443) else None
    netloc = f"{host}:{port}" if port else host
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(("", netloc, path, parts.query, ""))


def public_base_url(request: Request) -> str:
    """Base URL for feed links: PUBLIC_BASE_URL if set, else the request's."""
    configured = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
    return configured or str(request.base_url).rstrip("/")


def transform_opml(content: bytes, podcasts: list[Podcast], base_url: str) -> tuple[bytes, list[dict]]:
    """Rewrite a feed list's URLs to match each podcast's mode.

    Mirror and strip podcasts point at their Adnihilator feed. Passthrough
    podcasts point at the original feed, so a list that already has an
    Adnihilator link for one goes back to the source. Feeds Adnihilator doesn't
    know stay as they are. Folders, titles and other attributes are kept.

    Returns:
        The new OPML and one entry per feed saying what happened to it.

    Raises:
        ValueError: If the OPML is malformed.
    """
    try:
        root = ET.fromstring(content)
    except ET.ParseError as e:
        raise ValueError(f"Invalid XML: {e}")
    body = root.find("body")
    if body is None:
        raise ValueError("OPML missing <body> element")

    by_source = {normalize_feed_url(p.source_rss_url): p for p in podcasts}
    by_token = {p.feed_token: p for p in podcasts}
    base_host = normalize_feed_url(base_url + "/x").rsplit("/x", 1)[0]
    results: list[dict] = []

    for outline in body.iter("outline"):
        attr = "xmlUrl" if outline.get("xmlUrl") is not None else (
            "xmlurl" if outline.get("xmlurl") is not None else None
        )
        if attr is None:
            continue
        url = outline.get(attr) or ""
        title = outline.get("title") or outline.get("text") or ""

        podcast = by_source.get(normalize_feed_url(url))
        if podcast is None:
            normalized = normalize_feed_url(url)
            if normalized.startswith(base_host + "/"):
                match = _FEED_PATH.match(normalized[len(base_host):].split("?", 1)[0])
                if match:
                    podcast = by_token.get(match.group(1))

        if podcast is None:
            results.append({"title": title, "old_url": url, "new_url": url, "action": "unknown"})
            continue

        mode = podcast.effective_mode
        if mode == FeedMode.PASSTHROUGH:
            new_url = podcast.source_rss_url
        else:
            new_url = f"{base_url}/feed/{podcast.feed_token}.xml"
        outline.set(attr, new_url)
        results.append({
            "title": title or podcast.title or "",
            "old_url": url,
            "new_url": new_url,
            "mode": mode.value,
            "action": "unchanged" if new_url == url else "rewritten",
        })

    xml = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode").encode("utf-8")
    return xml, results


@router.post("/transform")
async def transform_opml_route(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Turn an exported feed list into one that uses Adnihilator's feeds.

    Upload the OPML from Pocket Casts (or any app). The answer holds the new
    OPML and a line per feed; import the new file back into the app.
    Nothing is saved and no podcasts are added.
    """
    content = await file.read(MAX_OPML_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(content) > MAX_OPML_BYTES:
        raise HTTPException(status_code=413, detail="OPML file is too large")
    if b"<!DOCTYPE" in content[:4096].upper() or b"<!ENTITY" in content.upper():
        raise HTTPException(status_code=400, detail="OPML with a DOCTYPE or entities isn't supported")

    podcasts = db.query(Podcast).all()
    try:
        opml, feeds = transform_opml(content, podcasts, public_base_url(request))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not feeds:
        raise HTTPException(status_code=400, detail="No feeds found in OPML file")

    counts = {"rewritten": 0, "unchanged": 0, "unknown": 0}
    for feed in feeds:
        counts[feed["action"]] += 1
    return {**counts, "feeds": feeds, "opml": opml.decode("utf-8")}
