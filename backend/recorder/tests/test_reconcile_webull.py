import json
from types import SimpleNamespace

from backend.recorder.reconcile_webull import collect


def reply(body, code=200):
    return SimpleNamespace(status_code=code, json=lambda: body)


def client(order_open, history):
    return SimpleNamespace(
        account_v2=SimpleNamespace(
            get_account_list=lambda: reply(
                [
                    {
                        "account_type": "EVENTS_CASH",
                        "account_id": "PRIVATE-ACCOUNT",
                        "account_number": "PRIVATE-NUMBER",
                    }
                ]
            ),
            get_account_balance=lambda account: reply(
                {
                    "total_asset_currency": "USD",
                    "total_cash_balance": "",
                    "total_market_value": "0.00101",
                    "account_currency_assets": [{"currency": "USD", "buying_power": "123.00101"}],
                }
            ),
            get_account_position=lambda account: reply(
                [
                    {
                        "symbol": "KXBTC15M-TEST",
                        "quantity": "1.25",
                        "event_outcome": "yes",
                        "position_id": "PRIVATE-POSITION",
                    }
                ]
            ),
        ),
        order_v3=SimpleNamespace(list_order_open=order_open, list_order_history=history),
    )


def test_complete_pages_keep_decimal_values_and_report_disagreement_without_ids():
    record = {
        "order_id": "PRIVATE-ORDER",
        "client_order_id": "PRIVATE-CLIENT-ID",
        "symbol": "KXBTC15M-TEST",
        "status": "SUBMITTED",
        "filled_quantity": "0",
        "total_quantity": "2",
        "instrument_type": "EVENT",
    }
    calls, times = [], []

    def order_open(account, pagination_key):
        assert account == "PRIVATE-ACCOUNT"
        calls.append(pagination_key)
        return reply(
            {
                "data": [] if pagination_key else [record],
                "pagination_key": None if pagination_key else "PRIVATE-CURSOR",
            }
        )

    def history(account, **kwargs):
        times.append((kwargs["start_time"], kwargs["end_time"]))
        return reply({"data": [{**record, "status": "FILLED", "filled_quantity": "2"}]})

    status, snapshot, issues = collect(client(order_open, history), pause=lambda delay: None)
    assert calls == [None, "PRIVATE-CURSOR"]
    assert times[0][0] < times[0][1]
    assert snapshot["balance"]["cash"] is None
    assert snapshot["balance"]["buying_power"] == "123.00101"
    assert snapshot["positions"][0]["quantity"] == "1.25"
    assert snapshot["recent_orders"][0]["filled_quantity"] == "2"
    assert "PRIVATE-" not in json.dumps(snapshot)
    assert status == "needs_review"
    assert issues == {
        "fills": "individual_us_executions_unverified",
        "orders": "open_and_history_disagree",
    }


def test_incomplete_pages_and_failed_reads_do_not_become_empty_sections():
    api = client(
        lambda account, **kwargs: reply({"data": [], "pagination_key": "repeated"}),
        lambda account, **kwargs: reply({}, 503),
    )
    status, snapshot, issues = collect(api, max_pages=2, pause=lambda delay: None)
    assert status == "needs_review"
    assert "open_orders" not in snapshot and "recent_orders" not in snapshot
    assert issues["open_orders"] == "invalid_cursor"
    assert issues["recent_orders"] == "http_503"


def test_unknown_account_does_not_read_financial_data():
    api = client(None, None)
    assert collect(api, "missing") == (
        "failed",
        {},
        {"account": "select_event_account", "fills": "individual_us_executions_unverified"},
    )
