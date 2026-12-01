"""Poll Webull account data using read-only methods and save the latest observation to Neon."""

import argparse
import logging
import os
import re
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

from backend.recorder.config import REPO_ROOT, WEBULL_HOSTS, load_env_file
from backend.recorder.probe_webull import response_body

log = logging.getLogger("recorder.reconcile")
MAX_ROWS = 2000
HISTORY_DAYS = 7


class SnapshotError(ValueError):
    pass


def read(call):
    status, body = response_body(call)
    if body is None:
        code = status.get("http_status")
        raise SnapshotError(f"http_{code}" if code else "request_failed")
    return body


def rows(body, key=None):
    if isinstance(body, dict):
        body = body.get(key, body.get("data"))
    if (
        not isinstance(body, list)
        or len(body) > MAX_ROWS
        or not all(isinstance(x, dict) for x in body)
    ):
        raise SnapshotError("invalid_rows")
    return body


def pages(call, max_pages, pause):
    result, seen, cursor = [], set(), None
    for page in range(max_pages):
        if page:
            pause(2.1)
        body = read(lambda cursor=cursor: call(cursor))
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise SnapshotError("unknown_pagination")
        result.extend(rows(body, "data"))
        if len(result) > MAX_ROWS:
            raise SnapshotError("row_limit")
        cursor = body.get("pagination_key")
        if cursor is None or cursor == "":
            return result
        if not isinstance(cursor, str) or len(cursor) > 4096 or cursor in seen:
            raise SnapshotError("invalid_cursor")
        seen.add(cursor)
    raise SnapshotError("page_limit")


def account_id(accounts, selected):
    if selected:
        matches = [row for row in accounts if row.get("account_id") == selected]
    else:
        matches = [
            row
            for row in accounts
            if "EVENTS_CASH" in (row.get("account_class"), row.get("account_type"))
        ]
    if len(matches) != 1:
        raise SnapshotError("select_event_account")
    identifier = matches[0].get("account_id")
    if not isinstance(identifier, str) or not identifier:
        raise SnapshotError("invalid_account")
    return identifier


def decimal_text(value):
    if value is None or value == "":
        return None
    if type(value) not in (str, int) or len(str(value)) > 64:
        raise SnapshotError("invalid_numeric_field")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise SnapshotError("invalid_numeric_field") from None
    if not number.is_finite():
        raise SnapshotError("invalid_numeric_field")
    return str(number)


def label(value):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:/ -]{1,96}", value):
        raise SnapshotError("invalid_label")
    return value


def order_rows(records):
    result = {}
    for record in records:
        key = record.get("order_id") or record.get("client_order_id")
        if not isinstance(key, str) or not key:
            raise SnapshotError("missing_order_id")
        item = {
            **{
                field: label(record.get(field))
                for field in (
                    "symbol",
                    "event_outcome",
                    "instrument_type",
                    "status",
                    "order_type",
                )
            },
            **{
                field: decimal_text(record.get(field))
                for field in (
                    "total_quantity",
                    "filled_quantity",
                    "filled_price",
                )
            },
        }
        if key in result and result[key] != item:
            raise SnapshotError("conflicting_order_rows")
        result[key] = item
    return result


def balance(body):
    if not isinstance(body, dict):
        raise SnapshotError("invalid_balance")
    assets = body.get("account_currency_assets")
    if body.get("total_asset_currency") != "USD" or not isinstance(assets, list):
        raise SnapshotError("invalid_balance")
    usd = [asset for asset in rows(assets) if asset.get("currency") == "USD"]
    if len(usd) != 1:
        raise SnapshotError("usd_balance_unavailable")
    return {
        "currency": "USD",
        "cash": decimal_text(body.get("total_cash_balance")),
        "buying_power": decimal_text(usd[0].get("buying_power")),
        "market_value": decimal_text(body.get("total_market_value")),
        "net_liquidation": decimal_text(body.get("total_net_liquidation_value")),
    }


def positions(body):
    if isinstance(body, dict) and body.get("pagination_key"):
        raise SnapshotError("positions_incomplete")
    return [
        {
            **{
                field: label(row.get(field))
                for field in ("symbol", "event_outcome", "instrument_type")
            },
            **{
                field: decimal_text(row.get(field))
                for field in ("quantity", "cost_price", "last_price")
            },
        }
        for row in rows(body, "positions")
    ]


def collect(client, selected=None, *, max_pages=5, pause=time.sleep, now=None):
    """Observe a single account. Report every failed or incomplete section explicitly."""
    snapshot, issues = {}, {"fills": "individual_us_executions_unverified"}
    try:
        identifier = account_id(
            rows(read(client.account_v2.get_account_list), "accounts"), selected
        )
    except SnapshotError as exc:
        issues["account"] = str(exc)
        return "failed", snapshot, issues

    end = now or datetime.now(UTC)
    start = end - timedelta(days=HISTORY_DAYS)
    stamp = lambda date: date.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    orders = client.order_v3
    calls = {
        "balance": lambda: balance(read(lambda: client.account_v2.get_account_balance(identifier))),
        "positions": lambda: positions(
            read(lambda: client.account_v2.get_account_position(identifier))
        ),
        "open_orders": lambda: order_rows(
            pages(
                lambda cursor: orders.list_order_open(identifier, pagination_key=cursor),
                max_pages,
                pause,
            )
        ),
        "recent_orders": lambda: order_rows(
            pages(
                lambda cursor: orders.list_order_history(
                    identifier, start_time=stamp(start), end_time=stamp(end), pagination_key=cursor
                ),
                max_pages,
                pause,
            )
        ),
    }
    for name, call in calls.items():
        try:
            snapshot[name] = call()
        except SnapshotError as exc:
            issues[name] = str(exc)

    opened, history = snapshot.get("open_orders", {}), snapshot.get("recent_orders", {})
    if any(
        opened[key]["status"] != history[key]["status"]
        or opened[key]["filled_quantity"] != history[key]["filled_quantity"]
        for key in opened.keys() & history.keys()
    ):
        issues["orders"] = "open_and_history_disagree"
    for name in ("open_orders", "recent_orders"):
        if name in snapshot:
            snapshot[name] = list(snapshot[name].values())
    return ("needs_review" if snapshot else "failed"), snapshot, issues


def save_observation(environment, started_at, status, snapshot, issues):
    from django.db import transaction

    from frontend.models import BrokerObservation

    with transaction.atomic():
        BrokerObservation.objects.get_or_create(environment=environment)
        return (
            BrokerObservation.objects.filter(environment=environment)
            .exclude(started_at__gte=started_at)
            .update(
                started_at=started_at,
                observed_at=datetime.now(UTC),
                status=status,
                snapshot=snapshot,
                issues=issues,
            )
        )


def refresh_requested_observation(broker):
    """Fulfill a dashboard request with HTTP reads on the Pi's existing broker client."""
    from django.db.models import F, Q
    from django.db.models.functions import Now

    from frontend.models import BrokerObservation

    request = (
        BrokerObservation.objects.filter(environment="prod", refresh_requested_at__isnull=False)
        .filter(Q(started_at__isnull=True) | Q(started_at__lt=F("refresh_requested_at")))
        .annotate(db_now=Now())
        .first()
    )
    if request is None:
        return
    started_at = max(request.db_now, request.refresh_requested_at)
    try:
        status, snapshot, issues = collect(broker.client, broker.account)
    except Exception:  # noqa: BLE001 - optional observation must not disrupt live execution.
        log.error("Requested Webull reconciliation failed")
        status, snapshot, issues = "failed", {}, {"account": "request_failed"}
    save_observation("prod", started_at, status, snapshot, issues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument("--interval", type=int, default=0, help="seconds between reads, 0 for once")
    parser.add_argument("--max-pages", type=int, default=5)
    parser.add_argument(
        "--check-only", action="store_true", help="print status without saving to Neon"
    )
    args = parser.parse_args()
    if args.interval != 0 and args.interval < 60 or not 1 <= args.max_pages <= 10:
        parser.error("interval must be 0 or at least 60 seconds, and max-pages must be 1–10")
    load_env_file(args.env_file)
    environment = os.getenv("WEBULL_ENV", "prod")
    key, secret = os.getenv("WEBULL_APP_KEY"), os.getenv("WEBULL_APP_SECRET")
    if (
        not key
        or not secret
        or environment not in WEBULL_HOSTS
        or os.getenv("WEBULL_REGION", "us") != "us"
    ):
        parser.error("US Webull credentials and a supported WEBULL_ENV are required")
    selected = os.getenv("WEBULL_RECONCILE_ACCOUNT_ID") or None
    if not args.check_only:
        os.environ.setdefault("DJANGO_SETTINGS_MODULE", "frontend.settings")
        import django
        from django.db import connection

        django.setup()
        if connection.vendor != "postgresql":
            parser.error("DATABASE_URL must point to PostgreSQL, or use --check-only")

    from webull.core.client import ApiClient
    from webull.trade.trade_client import TradeClient

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("webull").setLevel(logging.CRITICAL + 1)
    log.info("Starting read-only Webull check. Approve the Webull app prompt if requested.")
    with tempfile.TemporaryDirectory(prefix="tradematic-webull-reconcile-") as token_dir:
        try:
            api = ApiClient(key, secret, "us", connect_timeout=5, timeout=15)
            api.add_endpoint("us", WEBULL_HOSTS[environment]["http"])
            api.set_token_dir(token_dir)
            api.set_stream_logger(log_level=logging.CRITICAL + 1)
            client = TradeClient(api)
        except Exception:  # noqa: BLE001 - never emit signed SDK request details.
            log.error("Webull client initialization failed")
            return 1
        while True:
            started_at = datetime.now(UTC)
            status, snapshot, issues = collect(client, selected, max_pages=args.max_pages)
            saved = args.check_only
            if not args.check_only:
                try:
                    saved = bool(
                        save_observation(environment, started_at, status, snapshot, issues)
                    )
                except Exception:  # noqa: BLE001 - database exceptions can expose connection details.
                    log.error("Could not save Webull observation to Neon")
                finally:
                    connection.close()
            log.info("Webull observation %s; issues=%s", status, issues)
            if not args.interval:
                return int(status == "failed" or not saved)
            time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
