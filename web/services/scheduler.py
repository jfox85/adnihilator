"""Background scheduler for periodic tasks."""

import asyncio
import fcntl
import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _lock_path() -> Path:
    """Lock file shared by every web worker process on this host."""
    explicit = os.getenv("FEED_SYNC_LOCK_PATH")
    if explicit:
        return Path(explicit)
    database_path = os.getenv("DATABASE_PATH")
    base = Path(database_path).parent if database_path and database_path != ":memory:" else Path("/tmp")
    return base / "feed-sync.lock"


def _run_sync_once(session_factory) -> bool:
    """Run one full feed sync unless another process is already syncing.

    Blocking (network + SQLite) work, so callers run it in a worker thread.
    uvicorn runs several worker processes that each own a scheduler; an
    exclusive non-blocking file lock makes only one of them sync at a time.

    Returns:
        True if this call ran the sync, False if it was skipped.
    """
    from .feed_sync import sync_all_podcasts

    path = _lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("Feed sync already running in another process; skipping")
            return False
        try:
            db = session_factory()
            try:
                logger.info("Starting scheduled feed sync...")
                results = sync_all_podcasts(db)
                total_added = sum(r["added"] for r in results.values())
                errors = sum(1 for r in results.values() if r["error"])
                logger.info(
                    f"Feed sync complete: {len(results)} podcasts, "
                    f"{total_added} new episodes, {errors} errors"
                )
                try:
                    from .mirror import mark_all_mirror_candidates

                    queued = mark_all_mirror_candidates(db)
                    if queued:
                        logger.info(f"Queued {queued} episodes for mirroring")
                except Exception as e:
                    db.rollback()
                    logger.error(f"Queuing mirror copies failed: {e}")
            except Exception as e:
                logger.error(f"Feed sync failed: {e}")
            finally:
                db.close()
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
    return True


class FeedSyncScheduler:
    """Background scheduler that periodically syncs podcast feeds.

    Runs feed sync at configurable intervals with a random jitter
    to avoid looking automated (e.g., not exactly on the hour).
    """

    def __init__(
        self,
        session_factory,
        interval_seconds: int = 3600,  # Default: 1 hour
        jitter_seconds: int = 300,     # Default: +/- 5 minutes
    ):
        """Initialize the scheduler.

        Args:
            session_factory: SQLAlchemy session factory
            interval_seconds: Base interval between syncs
            jitter_seconds: Random jitter added to interval (0 to jitter_seconds)
        """
        self.session_factory = session_factory
        self.interval_seconds = interval_seconds
        self.jitter_seconds = jitter_seconds
        self._task: Optional[asyncio.Task] = None
        self._running = False

    def _get_next_interval(self) -> int:
        """Get the next sleep interval with random jitter."""
        jitter = random.randint(0, self.jitter_seconds)
        return self.interval_seconds + jitter

    async def _sync_all_feeds(self) -> None:
        """Sync all podcast feeds in a worker thread.

        The sync is blocking; running it on the event loop froze every
        request in this process for the full 2-5 minute sync.
        """
        await asyncio.to_thread(_run_sync_once, self.session_factory)

    async def _run_loop(self) -> None:
        """Main scheduler loop."""
        # Initial delay with jitter so we don't sync immediately on startup
        initial_delay = random.randint(60, 300)  # 1-5 minutes after startup
        logger.info(f"Feed sync scheduler started, first sync in {initial_delay}s")
        await asyncio.sleep(initial_delay)

        while self._running:
            try:
                await self._sync_all_feeds()
            except Exception as e:
                logger.error(f"Unexpected error in feed sync: {e}")

            # Wait for next interval
            interval = self._get_next_interval()
            next_sync = datetime.now().timestamp() + interval
            logger.info(
                f"Next feed sync in {interval}s "
                f"(at {datetime.fromtimestamp(next_sync).strftime('%H:%M:%S')})"
            )
            await asyncio.sleep(interval)

    def start(self) -> None:
        """Start the scheduler background task."""
        if self._running:
            return

        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("Feed sync scheduler initialized")

    async def stop(self) -> None:
        """Stop the scheduler."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("Feed sync scheduler stopped")


def _mirror_lock_path() -> Path:
    """Lock file so only one web worker process mirrors at a time."""
    return _lock_path().with_name("mirror.lock")


def _run_mirror_once(session_factory, store, batch_size: int) -> Optional[dict]:
    """Mirror one batch unless another process is already mirroring.

    Returns:
        The batch result, or None if another process held the lock.
    """
    from .mirror import run_mirror_batch

    path = _mirror_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        try:
            db = session_factory()
            try:
                result = run_mirror_batch(db, store, limit=batch_size)
                if result["mirrored"] or result["failed"]:
                    logger.info(f"Mirror batch: {result['mirrored']} copied, {result['failed']} failed")
                return result
            finally:
                db.close()
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


class MirrorScheduler:
    """Background loop that copies queued episodes' audio to R2.

    Keeps going while there is work (one batch after another) and sleeps for
    ``interval_seconds`` once the queue is empty.
    """

    def __init__(self, session_factory, store, interval_seconds: int = 300, batch_size: int = 3):
        self.session_factory = session_factory
        self.store = store
        self.interval_seconds = interval_seconds
        self.batch_size = batch_size
        self._task: Optional[asyncio.Task] = None
        self._running = False

    async def _run_loop(self) -> None:
        await asyncio.sleep(random.randint(30, 120))
        while self._running:
            busy = False
            try:
                result = await asyncio.to_thread(
                    _run_mirror_once, self.session_factory, self.store, self.batch_size
                )
                busy = bool(result and (result["mirrored"] or result["failed"]))
            except Exception as e:
                logger.error(f"Unexpected error in mirror batch: {e}")
            await asyncio.sleep(5 if busy else self.interval_seconds)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("Mirror scheduler started")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None


def create_mirror_scheduler(session_factory) -> Optional[MirrorScheduler]:
    """Create the mirror loop when the web service has R2 write credentials.

    Environment variables:
        R2_ACCESS_KEY, R2_SECRET_KEY, R2_BUCKET, R2_ENDPOINT: required to mirror
        MIRROR_ENABLED: set to "false" to disable (default: true)
        MIRROR_INTERVAL: idle wait in seconds between queue checks (default: 300)
        MIRROR_BATCH_SIZE: episodes per batch (default: 3)
    """
    if os.getenv("MIRROR_ENABLED", "true").lower() == "false":
        logger.info("Mirroring disabled via MIRROR_ENABLED=false")
        return None
    from .mirror import store_from_env

    store = store_from_env()
    if store is None:
        logger.info("Mirroring off: R2 write credentials are not set for the web service")
        return None
    return MirrorScheduler(
        session_factory,
        store,
        interval_seconds=int(os.getenv("MIRROR_INTERVAL", "300")),
        batch_size=int(os.getenv("MIRROR_BATCH_SIZE", "3")),
    )


def create_scheduler(session_factory) -> FeedSyncScheduler:
    """Create a scheduler with settings from environment variables.

    Environment variables:
        FEED_SYNC_INTERVAL: Sync interval in seconds (default: 3600)
        FEED_SYNC_JITTER: Random jitter in seconds (default: 300)
        FEED_SYNC_ENABLED: Set to "false" to disable (default: true)
    """
    enabled = os.getenv("FEED_SYNC_ENABLED", "true").lower() != "false"
    if not enabled:
        logger.info("Feed sync scheduler disabled via FEED_SYNC_ENABLED=false")
        return None

    interval = int(os.getenv("FEED_SYNC_INTERVAL", "3600"))
    jitter = int(os.getenv("FEED_SYNC_JITTER", "300"))

    logger.info(f"Feed sync scheduler configured: interval={interval}s, jitter={jitter}s")

    return FeedSyncScheduler(
        session_factory=session_factory,
        interval_seconds=interval,
        jitter_seconds=jitter,
    )
