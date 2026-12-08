"""FastAPI application for AdNihilator web service."""

import logging
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from .auth import (
    LoginRequiredError,
    SESSION_COOKIE,
    SESSION_MAX_AGE,
    check_credentials,
    create_session_token,
    safe_login_destination,
    verify_admin,
)
from .database import get_engine, init_db, get_session_factory
from .dependencies import get_db
from .routes import podcasts, api, feeds, opml, transcripts, transcript_ui, transcript_mcp
from .services.scheduler import create_mirror_scheduler, create_scheduler
from . import dependencies
from .values import finite_nonnegative_number

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Templates directory
TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def regex_replace(value: str, pattern: str, replacement: str) -> str:
    """Custom Jinja2 filter for regex replacement."""
    if value is None:
        return ""
    return re.sub(pattern, replacement, value)


def relative_time(dt: datetime | None) -> str:
    """Convert datetime to relative time string like '5m ago', '2h ago'."""
    if dt is None:
        return ""
    now = datetime.utcnow()
    diff = now - dt
    seconds = int(diff.total_seconds())

    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86400:
        return f"{seconds // 3600}h ago"
    if seconds < 604800:
        return f"{seconds // 86400}d ago"
    return dt.strftime("%b %d, %Y")


# Register custom filters
templates.env.filters["regex_replace"] = regex_replace
templates.env.filters["relative_time"] = relative_time
templates.env.filters["finite_number"] = finite_nonnegative_number


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    engine = init_db()
    dependencies.SessionFactory = get_session_factory(engine)

    # Start the feed sync scheduler
    scheduler = create_scheduler(dependencies.SessionFactory)
    if scheduler:
        scheduler.start()
    mirror_scheduler = create_mirror_scheduler(dependencies.SessionFactory)
    if mirror_scheduler:
        mirror_scheduler.start()

    yield

    # Stop the schedulers on shutdown
    if scheduler:
        await scheduler.stop()
    if mirror_scheduler:
        await mirror_scheduler.stop()


app = FastAPI(
    title="AdNihilator",
    description="Podcast ad removal service",
    version="0.1.0",
    lifespan=lifespan,
)

# Include routers
app.include_router(podcasts.router)
app.include_router(api.router)
app.include_router(feeds.router)
app.include_router(opml.router)
app.include_router(transcripts.router)
app.include_router(transcript_ui.router)
app.include_router(transcript_mcp.router)


@app.middleware("http")
async def bound_transcript_body(request: Request, call_next):
    """Bound streamed bodies before JSON parsing, including missing Content-Length."""
    limit = 12 * 1024 * 1024 + 4096 if request.url.path.startswith("/api/worker/transcripts/") else 65536
    if request.url.path.startswith("/api/worker/transcripts/") or request.url.path == "/mcp":
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                return JSONResponse({"detail": "Payload too large"}, status_code=413)
            body.extend(chunk)
        request._body = bytes(body)
    response = await call_next(request)
    if request.url.path.startswith(("/api/transcripts", "/api/worker/transcripts", "/transcripts")) or request.url.path == "/mcp":
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(LoginRequiredError)
async def login_redirect_handler(request: Request, exc: LoginRequiredError):
    return RedirectResponse(url=f"/login?next={exc.next_url}", status_code=303)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, next: str = "/"):
    return templates.TemplateResponse(
        request,
        "login.html",
        {"title": "Login", "next": safe_login_destination(next)},
    )


@app.post("/login")
async def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    next: str = Form("/"),
):
    next = safe_login_destination(next)
    if not check_credentials(username, password):
        return templates.TemplateResponse(
            request,
            "login.html",
            {"title": "Login", "next": next, "error": "Invalid credentials"},
            status_code=401,
        )
    response = RedirectResponse(url=next, status_code=303)
    response.set_cookie(
        SESSION_COOKIE,
        create_session_token(),
        max_age=SESSION_MAX_AGE,
        httponly=True,
        samesite="lax",
    )
    return response


@app.get("/logout")
async def logout():
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie(SESSION_COOKIE)
    return response

@app.get("/", response_class=HTMLResponse)
async def index(
    request: Request,
    db = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Dashboard home page."""
    from .models import Podcast

    from sqlalchemy import func as sa_func

    from .models import Episode

    podcasts = db.query(Podcast).order_by(Podcast.created_at.desc()).all()
    mirror_counts: dict[str, dict[str, int]] = {}
    for podcast_id, mirror_status, count in (
        db.query(Episode.podcast_id, Episode.mirror_status, sa_func.count(Episode.id))
        .filter(Episode.mirror_status.isnot(None))
        .group_by(Episode.podcast_id, Episode.mirror_status)
        .all()
    ):
        mirror_counts.setdefault(podcast_id, {})[mirror_status] = count

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "title": "Dashboard",
            "podcasts": podcasts,
            "mirror_counts": mirror_counts,
        },
    )


@app.get("/queue", response_class=HTMLResponse)
async def queue_page(
    request: Request,
    db = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Queue page showing all pending and processing episodes."""
    from .models import Episode, EpisodeStatus, Podcast

    # Get all pending and processing episodes with their podcasts
    episodes = (
        db.query(Episode, Podcast)
        .join(Podcast, Episode.podcast_id == Podcast.id)
        .filter(Episode.status.in_([EpisodeStatus.PENDING.value, EpisodeStatus.PROCESSING.value]))
        .order_by(
            # Processing first, then pending
            Episode.status.desc(),
            # Then by created/published date
            Episode.published_at.desc()
        )
        .all()
    )

    # Get recently completed episodes (last 10)
    recent_completed = (
        db.query(Episode, Podcast)
        .join(Podcast, Episode.podcast_id == Podcast.id)
        .filter(Episode.status == EpisodeStatus.COMPLETE.value)
        .order_by(Episode.updated_at.desc())
        .limit(10)
        .all()
    )

    # Get recently failed episodes (last 10)
    recent_failed = (
        db.query(Episode, Podcast)
        .join(Podcast, Episode.podcast_id == Podcast.id)
        .filter(Episode.status == EpisodeStatus.FAILED.value)
        .order_by(Episode.updated_at.desc())
        .limit(10)
        .all()
    )

    return templates.TemplateResponse(
        request,
        "queue.html",
        {
            "title": "Queue",
            "episodes": episodes,
            "recent_completed": recent_completed,
            "recent_failed": recent_failed,
        },
    )
