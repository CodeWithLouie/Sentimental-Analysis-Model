"""
Scheduler — runs the sentiment pipeline on a configurable interval.
Wraps APScheduler with clean start/stop and signal handling.

Usage:
  python scheduler.py                         # uses default interval from settings
  python scheduler.py --interval 6            # run every 6 hours
  python scheduler.py --tickers AAPL MSFT     # specific tickers
  python scheduler.py --at "08:00,12:00,16:00"  # run at specific times
"""

import logging
import signal
import sys
import time
from pathlib import Path
from typing import List, Optional

import click
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.triggers.cron import CronTrigger

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import (
    DEFAULT_TICKERS, SCHEDULE_INTERVAL_HOURS, SCHEDULE_START_ON_BOOT,
    LOG_LEVEL, LOG_FILE,
)
from main import run_pipeline, setup_logging

logger = logging.getLogger(__name__)


def _job(
    tickers: List[str],
    skip_reddit: bool,
    skip_google: bool,
    skip_yahoo: bool,
    skip_rss: bool,
) -> None:
    """Scheduled job wrapper — catches all exceptions to keep scheduler alive."""
    logger.info("═" * 60)
    logger.info("Scheduled run starting — tickers: %s", ", ".join(tickers))
    logger.info("═" * 60)
    try:
        scraped, scored = run_pipeline(
            tickers=tickers,
            skip_reddit=skip_reddit,
            skip_google=skip_google,
            skip_yahoo=skip_yahoo,
            skip_rss=skip_rss,
        )
        logger.info("Run complete — scraped=%d, scored=%d", scraped, scored)
    except Exception as e:
        logger.exception("Scheduled run failed: %s", e)


@click.command()
@click.option("--tickers", "-t", multiple=True, default=DEFAULT_TICKERS,
              help="Ticker symbols to track")
@click.option("--interval", "-i", default=SCHEDULE_INTERVAL_HOURS, type=int,
              help="Run interval in hours (default: from settings.py)")
@click.option("--at", "run_at", default=None,
              help="Run at specific times e.g. '08:00,12:00,16:00' (24h UTC, overrides --interval)")
@click.option("--skip-reddit",  is_flag=True)
@click.option("--skip-google",  is_flag=True)
@click.option("--skip-yahoo",   is_flag=True)
@click.option("--skip-rss",     is_flag=True)
@click.option("--log-level", default=LOG_LEVEL)
def main(tickers, interval, run_at, skip_reddit, skip_google, skip_yahoo, skip_rss, log_level):
    """Start the scheduled sentiment pipeline."""
    setup_logging(log_level)
    tickers = list(tickers)

    scheduler = BlockingScheduler(timezone="UTC")
    job_kwargs = dict(
        tickers=tickers,
        skip_reddit=skip_reddit,
        skip_google=skip_google,
        skip_yahoo=skip_yahoo,
        skip_rss=skip_rss,
    )

    if run_at:
        # Parse "08:00,12:00,16:00" → list of (hour, minute) tuples
        for t in run_at.split(","):
            t = t.strip()
            h, m = map(int, t.split(":"))
            scheduler.add_job(
                _job,
                trigger=CronTrigger(hour=h, minute=m),
                kwargs=job_kwargs,
                name=f"sentiment_{t}",
                max_instances=1,
                coalesce=True,
            )
        logger.info("Scheduler configured for times: %s (UTC)", run_at)
    else:
        scheduler.add_job(
            _job,
            trigger=IntervalTrigger(hours=interval),
            kwargs=job_kwargs,
            name="sentiment_interval",
            max_instances=1,
            coalesce=True,
        )
        logger.info("Scheduler configured: every %d hours", interval)

    # ── Graceful shutdown ─────────────────────────────────────────────────────
    def _shutdown(signum, frame):
        logger.info("Shutdown signal received — stopping scheduler …")
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # ── Optionally run immediately on start ───────────────────────────────────
    if SCHEDULE_START_ON_BOOT:
        logger.info("Running pipeline immediately on start …")
        _job(**job_kwargs)

    logger.info("Scheduler started. Next runs:")
    for job in scheduler.get_jobs():
        logger.info("  • %s → next: %s", job.name, job.next_run_time)

    logger.info("Press Ctrl+C to stop.\n")
    scheduler.start()


if __name__ == "__main__":
    main()
