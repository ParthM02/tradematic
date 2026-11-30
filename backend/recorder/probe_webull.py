"""Read-only, redacted Webull reconciliation-capability probe.

Run with ``uv run --group recorder python -m backend.recorder.probe_webull``.
The SDK may request approval in the Webull app. No order mutation is performed.
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

from backend.recorder.config import REPO_ROOT, WEBULL_HOSTS, load_env_file

FIELDS = frozenset(
    {
        "account_id",
        "account_type",
        "client_order_id",
        "order_id",
        "position_id",
        "execution_id",
        "instrument_type",
        "event_outcome",
        "symbol",
        "status",
        "order_type",
        "quantity",
        "total_quantity",
        "filled_quantity",
        "filled_price",
        "cost_price",
        "last_price",
        "unrealized_profit_loss",
        "fee",
        "fees",
        "commission",
        "time_in_force",
        "place_time_at",
        "filled_time_at",
        "execution_time",
        "pagination_key",
    }
)


def records(value):
    """Accept known response envelopes without treating arbitrary dicts as records."""
    if isinstance(value, list):
        return [entry for entry in value if isinstance(entry, dict)]
    if isinstance(value, dict):
        for key in ("data", "accounts", "orders", "positions", "executions"):
            if isinstance(value.get(key), list):
                return records(value[key])
            if isinstance(value.get(key), dict):
                nested = records(value[key])
                if nested:
                    return nested
    return []


def observed_fields(value):
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in FIELDS:
                found.add(key)
            found.update(observed_fields(item))
    elif isinstance(value, list):
        for item in value:
            found.update(observed_fields(item))
    return found


def first_client_order_id(value):
    if isinstance(value, dict):
        if isinstance(value.get("client_order_id"), str) and value["client_order_id"]:
            return value["client_order_id"]
        for item in value.values():
            found = first_client_order_id(item)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = first_client_order_id(item)
            if found:
                return found
    return None


def event_entries(value):
    if isinstance(value, dict):
        return int(value.get("instrument_type") == "EVENT") + sum(
            event_entries(item) for item in value.values()
        )
    if isinstance(value, list):
        return sum(event_entries(item) for item in value)
    return 0


def response_body(call):
    try:
        response = call()
        status = response.status_code
        if status != 200:
            return {"http_status": status}, None
        try:
            body = response.json()
        except (ValueError, TypeError):
            return {"http_status": status, "error": "invalid_json"}, None
        return {"http_status": status}, body
    except Exception as exc:  # noqa: BLE001 - SDK exception strings can contain sensitive request data.
        status = getattr(exc, "http_status", None)
        return {
            "error": "request_failed",
            **({"http_status": status} if type(status) is int and 100 <= status <= 599 else {}),
        }, None


def scan(call, max_pages, pause):
    """Read at most max_pages, reporting incomplete and unknown pagination explicitly."""
    result = {
        "pages": 0,
        "records": 0,
        "event_entries": 0,
        "fields": set(),
        "pagination": "unknown",
    }
    cursor = None
    seen = set()
    client_id = None
    for page in range(max_pages):
        if page:
            pause(1.1)
        status, body = response_body(lambda cursor=cursor: call(cursor))
        result.update(status)
        if body is None:
            result["pagination"] = "incomplete"
            break
        result["pages"] += 1
        result["records"] += len(records(body))
        result["event_entries"] += event_entries(body)
        result["fields"].update(observed_fields(body))
        client_id = client_id or first_client_order_id(body)
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            break
        next_cursor = body.get("pagination_key")
        if not next_cursor:
            result["pagination"] = "complete"
            break
        if not isinstance(next_cursor, str) or next_cursor in seen:
            result["pagination"] = "invalid_cursor"
            break
        seen.add(next_cursor)
        cursor = next_cursor
        result["pagination"] = "truncated"
    result["fields"] = sorted(result["fields"])
    return result, client_id


def probe(client, account_index, max_pages=3, pause=time.sleep):
    output = {"read_only": True, "account_index": account_index}
    status, body = response_body(client.account_v2.get_account_list)
    accounts = records(body)
    output["accounts"] = {**status, "count": len(accounts), "fields": sorted(observed_fields(body))}
    if body is None or account_index >= len(accounts):
        output["error"] = "account_unavailable"
        return output
    account_id = accounts[account_index].get("account_id")
    if not isinstance(account_id, str) or not account_id:
        output["error"] = "account_id_unavailable"
        return output

    status, body = response_body(lambda: client.account_v2.get_account_position(account_id))
    output["positions"] = {
        **status,
        "records": len(records(body)),
        "event_entries": event_entries(body),
        "fields": sorted(observed_fields(body)),
    }
    pause(1.1)
    output["open_orders"], open_id = scan(
        lambda cursor: client.order_v3.list_order_open(account_id, pagination_key=cursor),
        max_pages,
        pause,
    )
    pause(1.1)
    output["order_history"], history_id = scan(
        lambda cursor: client.order_v3.list_order_history(account_id, pagination_key=cursor),
        max_pages,
        pause,
    )
    client_id = open_id or history_id
    if client_id:
        pause(1.1)
        status, body = response_body(
            lambda: client.order_v3.get_order_detail(account_id, client_id)
        )
        output["order_detail"] = {**status, "fields": sorted(observed_fields(body))}
    else:
        output["order_detail"] = {"skipped": "no_observed_client_order_id"}
    pause(1.1)
    output["executions"], _ = scan(
        lambda cursor: client.order_v3.list_order_executions(account_id, pagination_key=cursor),
        max_pages,
        pause,
    )
    output["limitations"] = [
        "Only observed response fields are reported; empty data cannot prove field absence.",
        "The executions SDK documentation lists Hong Kong only; a US response needs independent verification.",
        "No order was submitted; client-ID idempotency and uncertain-submission recovery remain unverified.",
        "Open and history lists may lag; pagination limits and broker snapshot completeness require further checks.",
    ]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument(
        "--account-index", type=int, default=0, help="zero-based account-list index"
    )
    parser.add_argument(
        "--all-accounts", action="store_true", help="probe all accounts returned by Webull"
    )
    parser.add_argument("--pages", type=int, default=3, help="maximum pages per list, 1–10")
    args = parser.parse_args()
    if args.account_index < 0 or not 1 <= args.pages <= 10:
        parser.error("account-index must be nonnegative and pages must be 1–10")
    load_env_file(args.env_file)
    app_key, app_secret = os.getenv("WEBULL_APP_KEY", ""), os.getenv("WEBULL_APP_SECRET", "")
    env, region = os.getenv("WEBULL_ENV", "prod"), os.getenv("WEBULL_REGION", "us")
    if not app_key or not app_secret or env not in WEBULL_HOSTS or region != "us":
        print("Missing Webull credentials or unsupported environment/region.", file=sys.stderr)
        return 2
    # The SDK may log signed headers and request bodies; suppress SDK logging and file logging.
    logging.disable(logging.CRITICAL)
    from webull.core.client import ApiClient
    from webull.trade.trade_client import TradeClient

    print(
        "Connecting read-only; approve the Webull app prompt if requested.",
        file=sys.stderr,
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="tradematic-webull-probe-") as token_dir:
        try:
            api = ApiClient(app_key, app_secret, region, connect_timeout=5, timeout=15)
            api.add_endpoint(region, WEBULL_HOSTS[env]["http"])
            api.set_token_dir(token_dir)
            api.set_stream_logger(log_level=logging.CRITICAL + 1)
            client = TradeClient(api)
            if args.all_accounts:
                status, body = response_body(client.account_v2.get_account_list)
                accounts = records(body)
                if body is None:
                    result = {"error": "account_unavailable", "accounts": status}
                else:
                    result = {
                        "account_count": len(accounts),
                        "results": [probe(client, i, args.pages) for i in range(len(accounts))],
                    }
            else:
                result = probe(client, args.account_index, args.pages)
        except Exception:  # noqa: BLE001 - do not expose SDK exception details.
            print("Webull initialization failed; no response details printed.", file=sys.stderr)
            return 1
    print(json.dumps(result, indent=2))
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
