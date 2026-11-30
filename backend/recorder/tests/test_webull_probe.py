import json
from types import SimpleNamespace

from backend.recorder.probe_webull import probe, scan


class Response:
    def __init__(self, body, status=200):
        self.body = body
        self.status_code = status

    def json(self):
        return self.body


def test_probe_reports_fields_without_values_or_identifiers():
    calls = []

    def opened(account, pagination_key=None):
        calls.append(("open", account))
        return Response(
            {"data": [{"client_order_id": "private-order", "instrument_type": "EVENT"}]}
        )

    def detail(account, client_id):
        calls.append(("detail", client_id))
        return Response({"orders": [{"order_id": "private-broker-id", "filled_quantity": "2"}]})

    client = SimpleNamespace(
        account_v2=SimpleNamespace(
            get_account_list=lambda: Response([{"account_id": "private-account"}]),
            get_account_position=lambda account: Response(
                [{"position_id": "private-position", "quantity": "2"}]
            ),
        ),
        order_v3=SimpleNamespace(
            list_order_open=opened,
            list_order_history=lambda account, pagination_key=None: Response({"data": []}),
            get_order_detail=detail,
            list_order_executions=lambda account, pagination_key=None: Response({}, 403),
        ),
    )
    result = probe(client, 0, pause=lambda _: None)
    rendered = json.dumps(result)
    assert "private-" not in rendered
    assert result["open_orders"]["fields"] == ["client_order_id", "instrument_type"]
    assert result["order_detail"]["fields"] == ["filled_quantity", "order_id"]
    assert result["executions"]["http_status"] == 403
    assert ("detail", "private-order") in calls


def test_scan_marks_truncated_and_repeated_cursor():
    result, _ = scan(
        lambda _: Response({"data": [], "pagination_key": "secret-cursor"}), 1, lambda _: None
    )
    assert result["pagination"] == "truncated"
    assert "secret-cursor" not in json.dumps(result)
    result, _ = scan(
        lambda _: Response({"data": [], "pagination_key": "secret-cursor"}), 3, lambda _: None
    )
    assert result["pagination"] == "invalid_cursor"


def test_probe_sanitizes_exception_messages():
    def fail():
        raise RuntimeError("private-token")

    client = SimpleNamespace(account_v2=SimpleNamespace(get_account_list=fail))
    result = probe(client, 0, pause=lambda _: None)
    assert result["accounts"]["error"] == "request_failed"
    assert "private-token" not in json.dumps(result)
