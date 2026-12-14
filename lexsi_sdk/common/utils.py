from datetime import date, datetime, time, timedelta, timezone
import re
import warnings
from typing import Callable, Optional, Union
from lexsi_sdk.client.client import APIClient

from lexsi_sdk.common.live_plot import LiveMetricsPlotter, in_notebook
from lexsi_sdk.common.xai_uris import FETCH_EVENTS, POLL_EVENTS


def parse_float(s):
    """parse float from string, return None if not possible

    :param s: string to parse
    :return: float or None
    """
    try:
        return float(s)
    except ValueError:
        return None


def parse_datetime(s, format="%Y-%m-%d %H:%M:%S"):
    """Parse datetime from string, return None if not possible.

    Expression values may be date-only or ISO strings, so try the requested
    format first and then the common date/datetime formats used by datasets.
    """
    if not isinstance(s, str):
        return None
    for candidate in (
        format,
        "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(s, candidate)
        except ValueError:
            continue
    return None


def pretty_date(date: str) -> str:
    """return date in format dd-mm-YYYY HH:MM:SS

    :param date: str datetime
    :return: pretty datetime
    """
    try:
        datetime_obj = datetime.strptime(date, "%Y-%m-%dT%H:%M:%S.%f")
    except ValueError:
        try:
            datetime_obj = datetime.strptime(date, "%Y-%m-%d %H:%M:%S.%f")
        except ValueError:
            try:
                datetime_obj = datetime.fromisoformat(date)
            except ValueError:
                print("Date format invalid.")
                return date

    return datetime_obj.strftime("%d-%m-%Y %H:%M:%S")


def _fmt_metric(value) -> str:
    """Format a metric value for printing, tolerating non-numeric values.

    MLflow's REST API serializes non-finite metric values (``NaN``, ``Infinity``,
    ``-Infinity``) as strings, so a metric series can contain string values.
    Format real numbers with ``.4g`` and pass anything else through as-is so
    printing never crashes.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return f"{value:.4g}"


def _normalize_metrics(metrics: dict) -> dict:
    """Coerce metric values to real numbers, preserving every point.

    MLflow's REST API serializes non-finite values (``NaN``, ``Infinity``,
    ``-Infinity``) as strings. Convert those (and any numeric-looking string) to
    real floats so the data plots, prints and is numerically usable downstream.
    Points are kept — not dropped — so a diverged step still shows up (as a gap
    when plotted). Values that can't be parsed are left untouched.
    """
    def coerce(v):
        if isinstance(v, str):
            try:
                return float(v)
            except (ValueError, TypeError):
                return v
        return v

    return {
        key: [[point[0], coerce(point[1])] for point in points if point]
        for key, points in (metrics or {}).items()
    }


def raise_with_cleanup(primary: BaseException, cleanup: Optional[Callable] = None) -> None:
    """Raise ``primary`` after running optional ``cleanup``.

    If ``cleanup`` fails, attach that error via exception chaining so the
    original ``primary`` failure is not lost (issue #2160).

    :param primary: The error that must reach the caller.
    :param cleanup: Optional best-effort cleanup (e.g. delete uploaded file).
    """
    try:
        if cleanup is not None:
            cleanup()
    except Exception as cleanup_err:
        raise primary from cleanup_err
    raise primary


def extract_uploaded_path(res: dict) -> str:
    """Return ``metadata.filepath`` from a successful file-step response.

    Raises a clear error when the response has no usable path instead of
    failing later with AttributeError/TypeError (issue #2161).

    :param res: File-step response body.
    :return: Server-side filepath.
    """
    metadata = res.get("metadata") if isinstance(res, dict) else None
    path = metadata.get("filepath") if isinstance(metadata, dict) else None
    if not path:
        raise Exception("File upload step returned no file path")
    return path


def poll_events(
    api_client: APIClient,
    project_name: str,
    event_id: str,
    handle_failed_event: Optional[Callable] = None,
    progress_message: str = "progress",
    plot: bool = True,
):
    """Poll a long-running event stream and render incremental progress.

    Model and system metrics are plotted live (one chart per metric) in a Plotly
    figure when running in a notebook (Jupyter, VS Code or Colab). Outside a
    notebook — or when ``plot`` is False — the metrics fall back to printed
    summaries so CLI runs are not left blind.

    :param api_client: API client with streaming support.
    :param project_name: Project name owning the event.
    :param event_id: Identifier of the event to track.
    :param handle_failed_event: Optional callback to invoke on failure.
    :param progress_message: Label used when printing progress.
    :param plot: When False, always print raw metric summaries instead of
        plotting, even in environments where charts could be rendered.
    :return: None. Raises on failure events. Reconnects automatically if the
        stream drops mid-run (the event is resumed by ``event_id``).
    """
    last_message = ""
    log_length = 0
    progress = 0
    last_metric_step = None
    last_system_ts = None

    plot_enabled = plot and in_notebook()
    model_plotter = LiveMetricsPlotter("Model metrics", "step") if plot_enabled else None
    system_plotter = (
        LiveMetricsPlotter("System metrics", "timestamp", mode="lines") if plot_enabled else None
    )

    for event in api_client.stream(
        uri=f"{POLL_EVENTS}?project_name={project_name}&event_id={event_id}",
        method="GET",
        retry=True,
    ):
        details = event.get("details")

        if not event.get("success"):
            raise Exception(details)
        if details.get("event_logs"):
            print(details.get("event_logs")[log_length:])
            log_length = len(details.get("event_logs"))
        if details.get("message") != last_message:
            last_message = details.get("message")
            print(f"{details.get('message')}")

        model_metrics = _normalize_metrics(details.get("model_metrics") or {})
        system_metrics = _normalize_metrics(details.get("system_metrics") or {})

        if plot_enabled:
            try:
                model_plotter.update(model_metrics)
                system_plotter.update(system_metrics)
            except Exception as exc:
                warnings.warn(
                    f"Live metric plotting disabled, falling back to printed "
                    f"metrics: {exc!r}",
                    stacklevel=2,
                )
                plot_enabled = False

        if not plot_enabled:
            if model_metrics:
                latest_step = max(
                    (points[-1][0] for points in model_metrics.values() if points),
                    default=None,
                )
                if latest_step is not None and latest_step != last_metric_step:
                    last_metric_step = latest_step
                    summary = ", ".join(
                        f"{name}={_fmt_metric(points[-1][1])}"
                        for name, points in sorted(model_metrics.items())
                        if points
                    )
                    if summary:
                        print(f"  [model metrics] step {latest_step}: {summary}")

            if system_metrics:
                latest_ts = max(
                    (points[-1][0] for points in system_metrics.values() if points),
                    default=None,
                )
                if latest_ts is not None and latest_ts != last_system_ts:
                    last_system_ts = latest_ts
                    summary = ", ".join(
                        f"{name.replace('system/', '')}={_fmt_metric(points[-1][1])}"
                        for name, points in sorted(system_metrics.items())
                        if points
                    )
                    if summary:
                        print(f"  [system metrics]  {summary}")

        if details.get("progress"):
            if details.get("progress") != progress:
                progress = details.get("progress")
                print(f"{progress_message}: {progress}%")
            # display(HTML(f"<progress style='width:100%' value='{progress}' max='100'></progress>"))
        if details.get("status") in ("failed", "terminated"):
            primary = Exception(details.get("message"))
            if handle_failed_event:
                raise_with_cleanup(primary, handle_failed_event)
            raise primary


def _emit_metric_rows(label: str, metrics: dict, x_label: str, last_x):
    """Print metric rows (aligned by x) whose x is greater than ``last_x``.

    Metrics arrive as ``{name: [[x, y], ...]}`` cumulative series. Points are
    aligned by their x value so each printed row lists every metric logged at
    that x. On the first call (``last_x`` is None) the full history so far is
    printed — so a late-started stream still shows earlier points — and on later
    calls only rows newer than ``last_x`` print.

    :param label: Group label used in the line prefix, e.g. ``"model"``.
    :param metrics: mapping of ``{metric_name: [[x, y], ...]}``.
    :param x_label: Name of the x axis printed before each x value, e.g. ``"step"``.
    :param last_x: Highest x already printed (None on first call).
    :return: the highest x printed, or ``last_x`` unchanged if nothing was new.
    """
    rows: dict = {}
    for name, points in metrics.items():
        clean = name.replace("system/", "")
        for point in points:
            if point:
                rows.setdefault(point[0], {})[clean] = point[1]

    for x in sorted(rows):
        if last_x is not None and x <= last_x:
            continue
        summary = ", ".join(
            f"{name}={_fmt_metric(value)}" for name, value in sorted(rows[x].items())
        )
        if summary:
            x_str = int(x) if isinstance(x, float) and x.is_integer() else x
            print(f"  [{label} metrics] {x_label} {x_str}: {summary}")
        last_x = x
    return last_x


def fetch_event_metrics(
    api_client: APIClient,
    project_name: str,
    event_id: str,
    plot: bool = True,
) -> dict:
    """Stream an event's metrics from the ``events/poll`` stream and render live.

    Works for an event in **any** status. A *running* job streams live —
    updating the metric charts (or printing incremental summaries) on each poll
    tick — while a *completed*, *failed* or *terminated* job yields its final
    cumulative series in one shot. The series are cumulative, so the latest
    payload always supersedes earlier ones. The loop exits when the event
    reaches a terminal status (completed / failed / terminated) or the stream
    closes.

    Inside a notebook the metrics are plotted with :class:`LiveMetricsPlotter`
    (one subplot per metric, updated in place); outside a notebook — or when
    ``plot`` is False — incremental per-step summaries are printed instead.

    :param api_client: API client with streaming support.
    :param project_name: Project name owning the event.
    :param event_id: Identifier of the finetuning event to read metrics from.
    :param plot: When False, always print raw metric summaries instead of
        plotting, even in environments where charts could be rendered.
    :return: mapping with the final ``model_metrics`` and ``system_metrics``
        series. Reconnects automatically if the stream drops mid-run (the
        event is resumed by ``event_id``).
    """
    model_metrics: dict = {}
    system_metrics: dict = {}
    last_metric_step = None
    last_system_ts = None

    plot_enabled = plot and in_notebook()
    model_plotter = LiveMetricsPlotter("Model metrics", "step") if plot_enabled else None
    system_plotter = (
        LiveMetricsPlotter("System metrics", "timestamp", mode="lines") if plot_enabled else None
    )

    for event in api_client.stream(
        uri=f"{POLL_EVENTS}?project_name={project_name}&event_id={event_id}",
        method="GET",
        retry=True,
    ):
        details = event.get("details")
        if not event.get("success"):
            raise Exception(details)

        if details.get("model_metrics"):
            model_metrics = _normalize_metrics(details["model_metrics"])
        if details.get("system_metrics"):
            system_metrics = _normalize_metrics(details["system_metrics"])

        if plot_enabled:
            try:
                model_plotter.update(model_metrics)
                system_plotter.update(system_metrics)
            except Exception as exc:
                warnings.warn(
                    f"Live metric plotting disabled, falling back to printed "
                    f"metrics: {exc!r}",
                    stacklevel=2,
                )
                plot_enabled = False

        if not plot_enabled:
            if model_metrics:
                last_metric_step = _emit_metric_rows(
                    "model", model_metrics, "step", last_metric_step
                )
            if system_metrics:
                last_system_ts = _emit_metric_rows(
                    "system", system_metrics, "timestamp", last_system_ts
                )

        if details.get("status") in ("completed", "failed", "terminated"):
            break

    if not model_metrics and not system_metrics:
        print("No metrics found for the event")

    return {"model_metrics": model_metrics, "system_metrics": system_metrics}


def fetch_submitted_training_config(
    api_client: APIClient,
    project_name: str,
    details: dict,
    model_name: Optional[str],
) -> Optional[dict]:
    """Recover the config originally submitted for a model's training job.

    The overview drops data/sampling/toggle fields from the stored
    hyper-config; the original ``config`` payload survives on the training
    event (fine-tune / quantization / pruning). Looks that event up and
    returns its ``config``. Returns ``None`` when there is no training event,
    the lookup fails, or the caller lacks access (fetching events requires
    admin/manager access) — callers treat this as best-effort enrichment.
    """
    training_tasks = ["fine_tune_model", "quantize_model", "prune_model"]
    events = details.get("events") or {}
    if not any(task in events for task in training_tasks):
        return None

    target = model_name or (details.get("metadata") or {}).get("model_name")
    try:
        res = api_client.post(
            FETCH_EVENTS,
            {"project_name": project_name, "task_name": training_tasks},
        )
    except Exception:
        return None
    if not res.get("success"):
        return None

    for event in res.get("details") or []:
        params = event.get("params") or {}
        event_model = (params.get("metadata") or {}).get("model_name") or params.get(
            "model_name"
        )
        if event_model == target:
            return params.get("config") or None
    return None


UTC_TIME_RE = re.compile(
    r"^(?P<h>\d{2}):(?P<m>\d{2})(?P<tz>Z|[+-]\d{2}:\d{2})?$"
)


def to_utc_z(
    value: Optional[Union[str, datetime]],
    base_date: Optional[date] = None,
) -> Optional[str]:
    """Convert a time value to a UTC timestamp string ``YYYY-MM-DDTHH:MM:SS.000Z``.

    "HH:MM" is assumed UTC on ``base_date`` (today by default). Offset forms such
    as "14:30+05:30" are converted to UTC ("09:00" for IST). Full ISO timestamps
    are converted to UTC keeping their own date; timezone-naive values are
    treated as UTC.

    :param value: time to convert ("HH:MM", "HH:MMZ", "HH:MM±HH:MM", ISO timestamp or datetime)
    :param base_date: date to use for bare "HH:MM" inputs
    :return: UTC timestamp string with millisecond precision and Z suffix
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    if isinstance(value, str):
        match = UTC_TIME_RE.match(value)
        if match:
            hour = int(match.group("h"))
            minute = int(match.group("m"))
            tz_part = match.group("tz")
            tzinfo = timezone.utc
            if tz_part and tz_part != "Z":
                sign = 1 if tz_part[0] == "+" else -1
                tzh, tzm = map(int, tz_part[1:].split(":"))
                tzinfo = timezone(sign * timedelta(hours=tzh, minutes=tzm))
            base_date = base_date or datetime.now(timezone.utc).date()
            dt = datetime.combine(base_date, time(hour, minute, tzinfo=tzinfo))
        else:
            try:
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                raise ValueError(f"Invalid time value: {value!r}")
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    raise ValueError(f"Invalid time value: {value!r}")


def normalize_time(
    value: Optional[Union[str, datetime]],
    base_date: Optional[date] = None
) -> Optional[str]:

    if value is None:
        return None
    try:
        return to_utc_z(value, base_date)
    except ValueError:
        raise ValueError(
            "Time must be HH:MM, HH:MM±HH:MM, HH:MMZ, or an ISO timestamp"
        )


def normalize_schedule_times(server_config: Optional[dict]) -> dict:
    """Return a **flat** schedule dictionary matching the platform API contract
    for ``update_operational_hours`` and ``server_config`` payloads. The
    caller's dictionary is never modified, so a stored schedule can safely be
    passed again (e.g. to retry after a dropped connection).

    Accepts both shapes used across the SDK:

    - nested: ``{"custom_server_config": {"start": ..., "stop": ..., ...}}``
    - flat:   ``{"start": ..., "stop": ...}``

    ``start``/``stop`` may be ``"HH:MM"``, ``"HH:MM±HH:MM"``, ``"HH:MMZ"``,
    ISO timestamps, ``datetime`` objects or ``None``; they are normalized to
    UTC timestamps in ``YYYY-MM-DDTHH:MM:SS.000Z`` form (offset forms such as
    "14:30+05:30" are converted to UTC, i.e. "09:00"; bare ``HH:MM`` is assumed
    UTC on today's date). When a start/stop schedule is provided and ``op_hours``
    is not explicitly set, it defaults to ``True`` — the API only persists a
    schedule when ``op_hours`` is an explicit boolean.

    :param server_config: schedule dictionary with optional ``start`` and ``stop``
    :return: a new flat dictionary with normalized schedule fields
    """
    config = dict(server_config) if server_config else {}

    nested = config.pop("custom_server_config", None)
    if isinstance(nested, dict):
        config = {**config, **nested}

    start = normalize_time(config.get("start"))
    stop = normalize_time(config.get("stop"))

    if start and not stop:
        raise ValueError("If start is provided, stop cannot be None.")

    if stop and not start:
        raise ValueError("If stop is provided, start cannot be None.")

    shutdown_after = config.get("shutdown_after")
    if shutdown_after is not None:
        if isinstance(shutdown_after, bool) or not isinstance(shutdown_after, int) or not 1 <= shutdown_after <= 24:
            raise ValueError("shutdown_after must be an integer between 1 and 24 hours.")

    if start and stop:
        start_dt = datetime.fromisoformat(start)
        stop_dt = datetime.fromisoformat(stop)

        if stop_dt - start_dt < timedelta(minutes=15):
            raise ValueError("Stop time must be at least 15 minutes greater than start time.")

        if config.get("op_hours") is None:
            config["op_hours"] = True

    config["start"] = start
    config["stop"] = stop

    return config
