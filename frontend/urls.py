from django.urls import path

from frontend import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("orderbook/", views.orderbook, name="orderbook"),
    path("market-viewer/", views.market_viewer, name="market_viewer"),
    path("api/markets/", views.market_list, name="market_list"),
    path("api/market-series/", views.market_series, name="market_series"),
    path("api/markets/snapshot/", views.market_snapshot, name="market_snapshot"),
    path("docs/", views.documentation, name="documentation"),
    path("docs/spec/", views.scripting_spec, name="scripting_spec"),
    path("playground/", views.playground, name="playground"),
    path("saved-strategies/", views.saved_strategies, name="saved_strategies"),
    path("api/strategy/builder/", views.builder_script, name="builder_script"),
    path("api/strategy/replay/", views.replay_script, name="replay_script"),
    path("api/strategy/compile/", views.compile_script, name="compile_script"),
    path("api/strategy/versions/", views.strategy_versions, name="strategy_versions"),
    path("api/strategy/versions/<uuid:version_id>/", views.strategy_version, name="strategy_version"),
    path("api/strategy/assignment/", views.request_assignment, name="request_assignment"),
    path("api/runner/status/", views.runner_status, name="runner_status"),
    path("api/paper/orders/", views.paper_orders, name="paper_orders"),
    path("api/paper/orders/clear/", views.clear_paper_history, name="clear_paper_history"),
    path("broker-reconciliation/", views.broker_reconciliation, name="broker_reconciliation"),
    path("api/broker/reconciliation/refresh/", views.broker_refresh, name="broker_refresh"),
    path("api/replay/", views.replay, name="replay"),
]
