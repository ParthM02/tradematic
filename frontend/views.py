import ipaddress
import json
import math
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from functools import wraps
from pathlib import Path

import markdown
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import DatabaseError, connection, transaction
from django.db.models import Case, Count, DecimalField, F, Max, Q, Sum, When
from django.db.models.functions import Now
from django.http import HttpResponse, HttpResponseForbidden, JsonResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from backend.recorder.live_broker import WORKING
from backend.recorder.paper_strategy import initial_state
from frontend import easy_strategy, engine, script_replay, strategy_language
from frontend import kaggle_snapshot
from frontend import market_viewer as viewer
from frontend.grading_demo import snapshot_data
from frontend.models import (
    Assignment,
    BrokerObservation,
    LiveOrder,
    LiveRunner,
    LiveSettlement,
    PaperAccount,
    PaperEvent,
    RunnerStatus,
    SavedStrategy,
    SavedStrategyVersion,
)
from frontend.paper_portfolio import portfolio_snapshot
from frontend.strategy_store import validate_version


def local_request(request):
    try:
        return ipaddress.ip_address(request.META.get("REMOTE_ADDR", "")).is_loopback
    except ValueError:
        return False


def database_endpoint(view):
    @wraps(view)
    def wrapped(request, *args, **kwargs):
        try:
            if connection.vendor != "postgresql" and not settings.TRADEMATIC_DEMO_MODE and not getattr(
                settings, "STRATEGY_ALLOW_SQLITE", False
            ):
                return JsonResponse(
                    {
                        "error": "Postgres is not configured. Set DATABASE_URL before saving or activating strategies."
                    },
                    status=503,
                )
            return view(request, *args, **kwargs)
        except DatabaseError:
            return JsonResponse({"error": "The strategy database is unavailable."}, status=503)

    return wrapped


def dashboard(request):
    return render(request, "dashboard.html", {"active": "dashboard"})


def playground(request):
    return render(request, "playground.html", {"active": "playground"})


def saved_strategies(request):
    return render(request, "saved_strategies.html", {"active": "saved_strategies"})


@require_http_methods(["GET", "POST"])
@database_endpoint
def strategy_versions(request):
    if not local_request(request):
        return JsonResponse({"error": "Strategy management is available only locally."}, status=403)
    owner = "local"
    if request.method == "GET":
        try:
            offset = int(request.GET.get("offset", "0"))
            if not 0 <= offset <= 1000000:
                raise ValueError("Invalid offset.")
        except (TypeError, ValueError):
            return JsonResponse({"error": "Invalid saved-strategy offset."}, status=400)
        rows = (
            SavedStrategyVersion.objects.filter(strategy__owner=owner)
            .select_related("strategy")
            .order_by("-created_at", "-id")[offset : offset + 101]
        )
        page = list(rows)
        return JsonResponse(
            {
                "versions": [
                    {
                        "id": str(v.id),
                        "name": v.strategy.name,
                        "version": v.version_number,
                        "created_at": v.created_at.isoformat(),
                    }
                    for v in page[:100]
                ],
                "next_offset": offset + 100 if len(page) > 100 else None,
            }
        )
    try:
        if len(request.body) > 25000:
            raise ValueError("Script is too large.")
        payload = json.loads(request.body)
        if not isinstance(payload, dict):
            raise TypeError("Expected a JSON object.")
        artifact = strategy_language.compile_strategy(payload.get("source"))
        with transaction.atomic():
            strategy, _ = SavedStrategy.objects.get_or_create(
                owner=owner, name=artifact["strategy"]["name"]
            )
            strategy = SavedStrategy.objects.select_for_update().get(pk=strategy.pk)
            next_version = (
                strategy.versions.aggregate(value=Max("version_number"))["value"] or 0
            ) + 1
            version = SavedStrategyVersion.objects.create(
                strategy=strategy,
                version_number=next_version,
                artifact=artifact,
                artifact_sha256=artifact["sha256"],
                schema_version=artifact["schema_version"],
                language_version=artifact["language_version"],
            )
        return JsonResponse(
            {"id": str(version.id), "name": strategy.name, "version": next_version}, status=201
        )
    except strategy_language.StrategyError as exc:
        return JsonResponse({"error": f"Line {exc.line}: {exc.message}"}, status=400)
    except (TypeError, ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid strategy request."}, status=400)


@require_http_methods(["GET"])
@database_endpoint
def strategy_version(request, version_id):
    if not local_request(request):
        return JsonResponse({"error": "Strategy management is available only locally."}, status=403)
    owner = "local"
    version = SavedStrategyVersion.objects.filter(pk=version_id, strategy__owner=owner).first()
    if version is None:
        return JsonResponse({"error": "Strategy version not found."}, status=404)
    return JsonResponse({"artifact": version.artifact, "version": version.version_number})


@require_http_methods(["POST"])
@database_endpoint
def request_assignment(request):
    if not local_request(request):
        return JsonResponse({"error": "Strategy management is available only locally."}, status=403)
    if settings.TRADEMATIC_DEMO_MODE:
        return JsonResponse({"error": "Use Strategy Lab replay to run a strategy in the recorded demo."}, status=409)
    try:
        if len(request.body) > 1000:
            raise ValueError("Invalid assignment.")
        payload = json.loads(request.body)
        if not isinstance(payload, dict) or not isinstance(payload.get("enabled"), bool):
            raise TypeError("Invalid assignment.")
        mode = payload.get("mode", "paper")
        if mode not in ("paper", "live"):
            raise ValueError("Invalid execution mode.")
        expected = payload.get("expected_generation")
        if "expected_generation" in payload and (type(expected) is not int or expected < 0):
            raise ValueError("Invalid assignment generation.")
        version = None
        if payload["enabled"]:
            version = SavedStrategyVersion.objects.get(
                pk=payload.get("version_id"), strategy__owner="local"
            )
            validate_version(version)
        with transaction.atomic():
            Assignment.objects.get_or_create(pk=1)
            assignment = Assignment.objects.select_for_update().get(pk=1)
            if expected is not None and (
                assignment.generation != expected
                or not assignment.enabled
                or version is None
                or assignment.requested_version_id != version.pk
            ):
                return JsonResponse({"error": "The requested strategy changed. Refresh the Dashboard."}, status=409)
            if version and mode == "live" and not LiveRunner.objects.select_for_update().filter(
                pk=1, owner__isnull=False, lease_until__gt=Now()
            ).filter(Q(version__isnull=True) | Q(version=version)).exists():
                return JsonResponse({"error": "The Pi is unavailable for live trading with this version."}, status=409)
            assignment.generation += 1
            assignment.requested_version = version
            assignment.enabled = payload["enabled"]
            if version:
                assignment.mode = mode
            assignment.save()
        return JsonResponse({"generation": assignment.generation, "enabled": assignment.enabled})
    except (ValueError, TypeError, ValidationError, SavedStrategyVersion.DoesNotExist):
        return JsonResponse({"error": "Invalid or incompatible strategy version."}, status=400)


@require_http_methods(["GET"])
@never_cache
@database_endpoint
def runner_status(request):
    if not local_request(request):
        return JsonResponse({"error": "Runner status is available only locally."}, status=403)
    demo = settings.TRADEMATIC_DEMO_MODE
    assignment = None if demo else (
        Assignment.objects.filter(pk=1).select_related("requested_version__strategy").first()
    )
    status = None if demo else RunnerStatus.objects.filter(pk=1).select_related("loaded_version__strategy").first()
    dashboard = request.GET.get("dashboard") == "1"
    live_dashboard = dashboard and assignment and assignment.mode == "live"
    paper = None if live_dashboard else PaperAccount.objects.filter(pk=1).first()
    summary = None
    if paper:
        try:
            orders = paper.state["orders"]
            settled = [o for o in orders if o["status"] == "settled"]
            realized = sum((Decimal(o["quantity"] if o["side"] == o["outcome"] else 0) - Decimal(o["cost"]) for o in settled), Decimal(0))
            summary = {"cash": str(Decimal(paper.state["cash"])), "realized_pnl": str(realized), "fills": sum(o["status"] in ("filled", "settled") for o in orders), "pending": sum(o["status"] == "pending" for o in orders), "daily_halted": bool(paper.state["daily_halted"]), "updated_at": paper.updated_at.isoformat()}
            summary["open_contracts"] = sum(o["quantity"] for o in orders if o["status"] == "filled")
            try:
                summary["portfolio"] = portfolio_snapshot(paper.state)
            except (TypeError, ValueError, KeyError, ArithmeticError):
                summary["portfolio"] = {"error": "Portfolio details need review."}
        except (TypeError, ValueError, KeyError, InvalidOperation):
            summary = {"error": "Paper ledger needs review."}
    now = datetime.now(UTC)
    live = None if demo else LiveRunner.objects.filter(pk=1).first()
    live_fresh = bool(live and live.lease_until and live.lease_until > now)
    fresh = bool(
        status
        and status.last_successful_poll_at
        and timedelta(0) <= now - status.last_successful_poll_at <= timedelta(minutes=35)
    )
    return JsonResponse(
        {
            "database": connection.vendor,
            **({"demo": {"captured_at": snapshot_data()["captured_at"]}} if demo else {}),
            "paper": summary,
            **({"live_activity": live_dashboard_activity()} if live_dashboard else {}),
            "live": {
                "state": live.status if live_fresh or live.status == "stopped" else "unknown",
                "reason": live.reason if live_fresh else "",
                "generation": live.generation,
                "version_id": str(live.version_id) if live.version_id else None,
                "last_poll": live.last_poll_at.isoformat() if live.last_poll_at else None,
                "armed": live_fresh,
            } if live else None,
            "requested": {
                "enabled": assignment.enabled,
                "mode": assignment.mode,
                "generation": assignment.generation,
                "version_id": str(assignment.requested_version_id) if assignment.requested_version_id else None,
                "name": assignment.requested_version.strategy.name
                if assignment.requested_version
                else None,
                "version": assignment.requested_version.version_number
                if assignment.requested_version
                else None,
            }
            if assignment
            else None,
            "reported": {
                "state": status.state if fresh else "unknown",
                "generation": status.observed_generation,
                "version_id": str(status.loaded_version_id) if status.loaded_version_id else None,
                "name": status.loaded_version.strategy.name if status.loaded_version else None,
                "version": status.loaded_version.version_number if status.loaded_version else None,
                "last_poll": status.last_successful_poll_at.isoformat()
                if status.last_successful_poll_at
                else None,
                "reason": status.reason,
            }
            if status
            else None,
        }
    )


def live_dashboard_activity():
    payout = Case(
        When(side=F("settlement_outcome"), then=F("filled_quantity")),
        default=Decimal(0),
        output_field=DecimalField(),
    )
    orders = LiveOrder.objects.annotate(
        order_realized_pnl=Case(
            When(
                settled_at__isnull=False,
                settlement_outcome__in=("yes", "no"),
                filled_quantity__gt=0,
                filled_price__isnull=False,
                then=payout - F("filled_price") * F("filled_quantity"),
            ),
            output_field=DecimalField(),
        )
    )
    settlements = LiveSettlement.objects.all()
    settled_fills = Q(order_realized_pnl__isnull=False)
    totals = orders.aggregate(
        realized_pnl=Sum("order_realized_pnl", default=0),
        fees=Sum("broker_fees", filter=settled_fills, default=0),
        missing_fee_orders=Count("pk", filter=settled_fills & Q(broker_fees__isnull=True)),
        filled_contracts=Sum("filled_quantity", default=0),
        open_contracts=Sum("filled_quantity", filter=Q(settled_at__isnull=True), default=0),
        working_orders=Count("pk", filter=Q(status__in=WORKING, settled_at__isnull=True)),
    )
    fees = totals.pop("fees")
    return {
        **totals,
        "net_realized_pnl": (
            None if totals["missing_fee_orders"] else totals["realized_pnl"] - fees
        ),
        "orders": list(
            orders.order_by("-submitted_at", "-client_id").values(
                "submitted_at", "ticker", "side", "status", "quantity", "filled_quantity",
                "filled_price", "settlement_outcome", "settled_at",
                realized_pnl=F("order_realized_pnl"),
                strategy_name=F("version__strategy__name"),
                strategy_version=F("version__version_number"),
            )[:25]
        ),
        "settlements": list(
            settlements.order_by("-occurred_at", "-activity_id").values(
                "occurred_at", "ticker", "amount",
            )[:25]
        ),
    }


@require_http_methods(["GET"])
@database_endpoint
def paper_orders(request):
    """Present saved paper orders without exposing the entire account state."""
    if not local_request(request):
        return JsonResponse({"error": "Paper history is available only locally."}, status=403)
    try:
        offset = int(request.GET.get("offset", "0"))
        if not 0 <= offset <= 1000000:
            raise ValueError
    except (TypeError, ValueError):
        return JsonResponse({"error": "Invalid history offset."}, status=400)
    account = PaperAccount.objects.filter(pk=1).first()
    if account is None:
        return JsonResponse({"orders": [], "next_offset": None})
    try:
        orders = account.state["orders"]
        if not isinstance(orders, list):
            raise TypeError

        def submitted(order):
            value = float(order.get("submitted_at", 0))
            if not math.isfinite(value) or value < 0:
                raise ValueError
            return value

        page = sorted(orders, key=submitted, reverse=True)[offset : offset + 26]
        version_ids = set()
        for order in page[:25]:
            if order.get("version_id"):
                version_ids.add(uuid.UUID(str(order["version_id"])))
        versions = {
            str(version.id): f"{version.strategy.name} · v{version.version_number}"
            for version in SavedStrategyVersion.objects.filter(id__in=version_ids).select_related(
                "strategy"
            )
        }
        result = []
        for order in page[:25]:
            status = order["status"]
            quantity = int(order["quantity"])
            side = order["side"]
            if (
                quantity < 1
                or side not in {"yes", "no"}
                or status not in {"pending", "filled", "settled", "expired", "unfilled"}
            ):
                raise ValueError
            price = order.get("fill_price")
            if price is not None and (
                not math.isfinite(float(price)) or not 0 <= float(price) <= 1
            ):
                raise ValueError
            pnl = None
            if status == "settled":
                if order.get("outcome") not in {"yes", "no"}:
                    raise ValueError
                cost = Decimal(str(order["cost"]))
                if not cost.is_finite():
                    raise ValueError
                pnl = str(Decimal(quantity if side == order["outcome"] else 0) - cost)
            result.append(
                {
                    "ticker": str(order["ticker"]),
                    "side": side,
                    "quantity": quantity,
                    "status": status,
                    "type": order.get("type"),
                    "limit": order.get("limit"),
                    "fill_price": price,
                    "submitted_at": submitted(order),
                    "filled_at": order.get("filled_at"),
                    "close": order.get("close"),
                    "outcome": order.get("outcome"),
                    "realized_pnl": pnl,
                    "strategy": versions.get(str(order.get("version_id"))),
                }
            )
        return JsonResponse(
            {
                "orders": result,
                "next_offset": offset + 25 if len(page) > 25 else None,
                "updated_at": account.updated_at.isoformat(),
            }
        )
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, InvalidOperation):
        return JsonResponse({"error": "Paper history needs review."}, status=503)


@require_http_methods(["POST"])
@database_endpoint
def clear_paper_history(request):
    if not local_request(request):
        return JsonResponse({"error": "Paper history can only be cleared locally."}, status=403)
    with transaction.atomic():
        account = PaperAccount.objects.select_for_update().filter(pk=1).first()
        cleared_orders = 0
        if account is not None:
            try:
                capital = Decimal(account.state["capital"])
                if not capital.is_finite() or not 1 <= capital <= 10000000:
                    raise ValueError
            except (KeyError, TypeError, ValueError, InvalidOperation):
                return JsonResponse(
                    {"error": "Paper account starting cash needs review."}, status=409
                )
            orders = account.state.get("orders")
            if isinstance(orders, list):
                cleared_orders = len(orders)
            account.state = initial_state(str(capital))
            # A worker using the old account snapshot must reload before its next write.
            account.revision += 1
            account.save(update_fields=["state", "revision", "updated_at"])
        PaperEvent.objects.all().delete()
    return JsonResponse({"cleared_orders": cleared_orders})


@require_http_methods(["GET"])
@never_cache
def broker_reconciliation(request):
    if not local_request(request):
        return HttpResponseForbidden("Broker observations are available only locally.")
    if settings.TRADEMATIC_DEMO_MODE:
        return render(request, "broker_reconciliation.html")
    try:
        live = LiveRunner.objects.filter(pk=1).first()
        orders = list(LiveOrder.objects.order_by("-submitted_at")[:25])
        settlements = list(LiveSettlement.objects.order_by("-occurred_at")[:25])
    except DatabaseError:
        return render(request, "broker_reconciliation.html", {"database_unavailable": True}, status=503)
    return render(request, "broker_reconciliation.html", {
        "live": live,
        "live_fresh": bool(live and live.lease_until and live.lease_until > datetime.now(UTC)),
        "orders": orders,
        "settlements": settlements,
    })


@require_http_methods(["GET", "POST"])
@never_cache
@database_endpoint
def broker_refresh(request):
    if not local_request(request):
        return JsonResponse({"error": "Webull reconciliation is available only locally."}, status=403)
    if settings.TRADEMATIC_DEMO_MODE:
        return JsonResponse({"error": "Webull is disconnected in the recorded demo."}, status=409)
    if request.method == "POST":
        if not LiveRunner.objects.filter(pk=1, owner__isnull=False, lease_until__gt=Now()).exists():
            return JsonResponse({"error": "The Pi’s Webull worker is unavailable."}, status=409)
        with transaction.atomic():
            BrokerObservation.objects.get_or_create(environment="prod")
            observation = (
                BrokerObservation.objects.select_for_update()
                .annotate(db_now=Now())
                .get(pk="prod")
            )
            if not observation.refresh_requested_at or (
                observation.started_at and observation.started_at >= observation.refresh_requested_at
            ):
                observation.refresh_requested_at = max(
                    observation.db_now,
                    observation.started_at + timedelta(microseconds=1)
                    if observation.started_at else observation.db_now,
                )
                observation.save(update_fields=["refresh_requested_at"])
    else:
        observation = BrokerObservation.objects.filter(pk="prod").first()

    pending = bool(observation and observation.refresh_requested_at and (
        not observation.started_at or observation.started_at < observation.refresh_requested_at
    ))
    return JsonResponse({
        "pending": pending,
        "observed_at": observation.observed_at if observation else None,
        "status": observation.status if observation and observation.observed_at else None,
    }, status=202 if pending and request.method == "POST" else 200)


def replay(request):
    try:
        q = request.GET
        start = datetime.strptime(q.get("start", ""), "%Y-%m-%d").replace(tzinfo=UTC)
        end = datetime.strptime(q.get("end", ""), "%Y-%m-%d").replace(tzinfo=UTC) + timedelta(
            days=1
        )
        if not 0 < (end - start).days <= 71:
            raise ValueError("Choose a date range of at most 31 days.")

        def number(key, default, low, high, integer=False):
            value = float(q.get(key, default))
            if (
                not math.isfinite(value)
                or not low <= value <= high
                or (integer and not value.is_integer())
            ):
                raise ValueError(f"Invalid {key.replace('_', ' ')}.")
            return int(value) if integer else value

        assets = q.getlist("asset") or ["BTC"]
        if len(set(assets)) != len(assets) or any(
            asset not in ("BTC", "ETH", "SOL") for asset in assets
        ):
            raise ValueError("Invalid asset selection.")
        capital = number("capital", 10000, 100, 10000000)
        params = {"capital": capital / len(assets)}
        mode = q.get("mode")
        if mode == "coin":
            params.update(
                lookback=number("lookback", 5, 1, 1440, True),
                threshold=number("threshold", 0.05, 0, 50),
                allocation=number("allocation", 100, 1, 100),
                fee=number("fee", 10, 0, 1000),
                rule=q.get("rule", "momentum"),
                stop_loss=number("stop_loss", 0, 0, 100),
                take_profit=number("take_profit", 0, 0, 1000),
                max_hold=number("max_hold", 0, 0, 10080, True),
                cooldown=number("cooldown", 0, 0, 1440, True),
            )
            if params["rule"] not in ("momentum", "reversion"):
                raise ValueError("Invalid strategy.")
            runner = engine.coin
        elif mode == "prediction":
            if (end - start).days > 7:
                raise ValueError("Prediction replay supports at most seven UTC days.")
            source = easy_strategy.builder_source(q)
            artifact = strategy_language.compile_strategy(source)
            fee_model = q.get("fee_model", "fixed")
            if fee_model not in ("fixed", "kalshi", "polymarket"):
                raise ValueError("Invalid fee model.")
            result = script_replay.run(
                artifact,
                start,
                end,
                capital,
                number("contract_fee", 1, 0, 100),
                book_age_ms=int(number("max_age", 10, 0.1, 300) * 1000),
                spot_age_ms=int(number("spot_max_age", 10, 0.1, 300) * 1000),
                latency_ms=number("latency", 0, 0, 60000, True),
                settlement_delay_ms=number("settlement_delay", 0, 0, 604800, True) * 1000,
                fee_model=fee_model,
            )
            return JsonResponse(result)
        else:
            raise ValueError("Invalid market type.")
        start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
        results = []
        for asset in assets:
            try:
                result = runner({**params, "asset": asset}, start_ms, end_ms)
            except ValueError as exc:
                raise ValueError(f"{asset}: {exc}") from exc
            result["detail"] = f"{asset}: {result['detail']}"
            results.append(result)
        return JsonResponse(engine.combine(results, capital, start_ms, end_ms))
    except (ValueError, OSError) as exc:
        return JsonResponse({"error": str(exc)}, status=400)


def market_viewer(request):
    return render(request, "market_viewer.html", {"active": "market_viewer"})


@require_http_methods(["GET", "POST"])
@never_cache
def market_snapshot(request):
    if not local_request(request):
        return JsonResponse({"error": "Fetching a Kaggle snapshot is available only locally."}, status=403)
    if settings.TRADEMATIC_DEMO_MODE:
        return JsonResponse({"error": "The recorded demo uses bundled local replay data."}, status=409)
    try:
        state = kaggle_snapshot.start() if request.method == "POST" else kaggle_snapshot.status()
    except OSError:
        return JsonResponse({"error": "The local Kaggle snapshot directory is unavailable."}, status=503)
    return JsonResponse(state, status=202 if request.method == "POST" and state["state"] == "running" else 200)


def market_list(request):
    try:
        return JsonResponse(
            {
                "markets": viewer.list_markets(
                    request.GET.get("asset", "BTC"),
                    request.GET.get("duration", "15m"),
                    request.GET.get("date", ""),
                )
            }
        )
    except (ValueError, OSError) as exc:
        return JsonResponse({"error": str(exc)}, status=400)


def market_series(request):
    try:
        return JsonResponse(
            viewer.series(
                request.GET.get("asset", "BTC"),
                request.GET.get("duration", "15m"),
                request.GET.get("date", ""),
                request.GET.get("ticker", ""),
            )
        )
    except (ValueError, OSError) as exc:
        return JsonResponse({"error": str(exc)}, status=400)


def compile_script(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required."}, status=405)
    if len(request.body) > 25000:
        return JsonResponse({"error": "Request is too large."}, status=400)
    try:
        payload = json.loads(request.body)
        if not isinstance(payload, dict):
            return JsonResponse({"error": "Expected a JSON object."}, status=400)
        return JsonResponse({"artifact": strategy_language.compile_strategy(payload.get("source"))})
    except strategy_language.StrategyError as exc:
        return JsonResponse(
            {"error": exc.message, "line": exc.line, "column": exc.column}, status=400
        )
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid JSON request."}, status=400)


def documentation(request):
    guide = Path(__file__).parent / "STRATEGY_SCRIPTING.md"
    text = guide.read_text(encoding="utf-8").replace("../SCRIPTING_SPEC.md", "/docs/spec/")
    renderer = markdown.Markdown(extensions=["fenced_code", "tables", "toc"])
    content = renderer.convert(text)
    return render(request, "docs.html", {"active": "docs", "content": content})


def scripting_spec(request):
    path = Path(__file__).resolve().parent.parent / "SCRIPTING_SPEC.md"
    return HttpResponse(path.read_text(encoding="utf-8"), content_type="text/plain; charset=utf-8")


def replay_script(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required."}, status=405)
    if len(request.body) > 25000:
        return JsonResponse({"error": "Request is too large."}, status=400)
    try:
        payload = json.loads(request.body)
        if not isinstance(payload, dict):
            return JsonResponse({"error": "Expected a JSON object."}, status=400)
        start = datetime.strptime(payload.get("start", ""), "%Y-%m-%d").replace(tzinfo=UTC)
        end = datetime.strptime(payload.get("end", ""), "%Y-%m-%d").replace(tzinfo=UTC) + timedelta(
            days=1
        )
        if not 0 < (end - start).days <= 7:
            raise ValueError("Choose a range of at most seven UTC days.")
        capital = float(payload.get("capital", 10000))
        fee = float(payload.get("fee", 1))
        book_age = float(payload.get("book_age", 2))
        spot_age = float(payload.get("spot_age", 10))
        latency = float(payload.get("latency", 0))
        settlement_delay = float(payload.get("settlement_delay", 0))
        fee_model = payload.get("fee_model", "fixed")
        if (
            not math.isfinite(capital)
            or not 100 <= capital <= 10000000
            or not math.isfinite(fee)
            or not 0 <= fee <= 100
            or not math.isfinite(book_age)
            or not 0.1 <= book_age <= 300
            or not math.isfinite(spot_age)
            or not 0.1 <= spot_age <= 300
            or not math.isfinite(latency)
            or not 0 <= latency <= 60000
            or not latency.is_integer()
            or not math.isfinite(settlement_delay)
            or not 0 <= settlement_delay <= 604800
            or not settlement_delay.is_integer()
            or fee_model not in ("fixed", "kalshi", "polymarket")
        ):
            raise ValueError(
                "Invalid replay setting; check capital, fees, ages, latency, and settlement delay."
            )
        artifact = strategy_language.compile_strategy(payload.get("source"))
        return JsonResponse(
            script_replay.run(
                artifact,
                start,
                end,
                capital,
                fee,
                book_age_ms=int(book_age * 1000),
                spot_age_ms=int(spot_age * 1000),
                latency_ms=int(latency),
                settlement_delay_ms=int(settlement_delay) * 1000,
                fee_model=fee_model,
            )
        )
    except strategy_language.StrategyError as exc:
        return JsonResponse(
            {"error": f"Line {exc.line}, column {exc.column}: {exc.message}"}, status=400
        )
    except (ValueError, TypeError, OSError) as exc:
        return JsonResponse({"error": str(exc)}, status=400)


def builder_script(request):
    try:
        source = easy_strategy.builder_source(request.GET)
        strategy_language.compile_strategy(source)
        return JsonResponse({"source": source})
    except (ValueError, TypeError) as exc:
        return JsonResponse({"error": str(exc)}, status=400)


def orderbook(request):
    return render(request, "orderbook.html", {"active": "orderbook"})
