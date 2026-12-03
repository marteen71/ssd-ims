"""Tests for tariff register readings (Registrové údaje): parsing, API client,
counter → delta conversion and statistics import."""

import asyncio
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import ClientSession

from custom_components.ssd_ims.api_client import SsdImsApiClient
from custom_components.ssd_ims.const import (
    CONF_POD_NAME_MAPPING,
    CONF_PRICE_NT,
    CONF_PRICE_NT_ENTITY,
    CONF_PRICE_VT,
    CONF_PRICE_VT_ENTITY,
    CONF_VT_HOURS,
    REGISTRY_HISTORY_START,
)
from custom_components.ssd_ims.coordinator import RegisterPeriod, SsdImsDataCoordinator
from custom_components.ssd_ims.helpers import PriceHistory
from custom_components.ssd_ims.models import REGISTRY_COLUMNS, RegistryReading

POD_ID = "99XXX1234560000G"


def _reading(
    when: datetime,
    vt: float,
    nt: float,
    serial: str = "M1",
    max_demand: float = 3.0,
) -> RegistryReading:
    return RegistryReading(
        serial_number=serial,
        reading_time=when,
        max_demand=max_demand,
        consumption_total=vt + nt,
        consumption_tariff1=vt,
        consumption_tariff2=nt,
        supply_total=0.0,
    )


class TestRegistryReadingModel:
    def test_from_row_parses_portal_row(self):
        row = [
            "340016976",
            "2026-10-31T23:00:00.0000000Z",
            3.244,
            6295.263,
            350.743,
            5944.52,
            0,
        ]
        reading = RegistryReading.from_row(row)
        assert reading.serial_number == "340016976"
        assert reading.reading_time == datetime(2026, 10, 31, 23, tzinfo=UTC)
        assert reading.max_demand == 3.244
        assert reading.consumption_tariff1 == 350.743
        assert reading.consumption_tariff2 == 5944.52
        assert reading.supply_total == 0

    def test_from_row_keeps_seconds_of_ad_hoc_reading(self):
        reading = RegistryReading.from_row(
            ["1", "2026-10-24T18:21:10.0000000Z", None, None, 1.0, 2.0, None]
        )
        assert reading.reading_time == datetime(2026, 10, 24, 18, 21, 10, tzinfo=UTC)
        assert reading.max_demand is None

    def test_from_row_rejects_short_row(self):
        with pytest.raises(ValueError):
            RegistryReading.from_row(["1", "2026-10-31T23:00:00Z"])


class TestGetRegistryData:
    @pytest.fixture
    async def api_client(self):
        session = ClientSession()
        client = SsdImsApiClient(session)
        client._authenticated = True
        pod = MagicMock()
        pod.id = POD_ID
        pod.value = "session_value"
        pod.text = f"{POD_ID} (Home)"
        client._pods_cache = [pod]
        client._pods_cache_ts = datetime.now(UTC)
        yield client
        await session.close()

    async def test_request_payload_and_sorted_parsing(self, api_client, caplog):
        response_body = {
            "columns": [],
            "page": {"totalRows": 3, "currentPage": 1, "pageSize": 500},
            "rows": [
                {"values": ["M1", "2026-10-31T23:00:00.0000000Z", 3, 30, 3, 27, 0]},
                {"values": ["M1", "2026-09-30T22:00:00.0000000Z", 2, 20, 2, 18, 0]},
                {"values": ["garbage"]},
            ],
        }
        with patch.object(api_client._session, "request") as mock_request:
            mock_response = AsyncMock()
            mock_response.json = AsyncMock(return_value=response_body)
            mock_response.status = 200
            mock_response.headers = {"content-type": "application/json"}
            mock_request.return_value.__aenter__.return_value = mock_response

            readings = await api_client.get_registry_data(
                POD_ID,
                datetime(2025, 10, 1, tzinfo=UTC),
                datetime(2026, 11, 9, tzinfo=UTC),
            )

        # Unparseable row skipped (without logging it — rows contain the
        # meter serial), remaining rows sorted by time.
        assert "garbage" not in caplog.text
        # Unparseable row skipped, remaining rows sorted by time.
        assert [r.consumption_tariff1 for r in readings] == [2, 3]

        payload = mock_request.call_args.kwargs["json"]
        assert [c["member"] for c in payload["columns"]] == list(REGISTRY_COLUMNS)
        pod_filter = payload["filters"][0]
        assert pod_filter["member"] == "pointOfDeliveryId"
        assert pod_filter["value"] == "session_value"
        assert payload["filters"][1]["value"] == "2025-10-01T00:00:00.000Z"
        assert payload["filters"][2]["value"] == "2026-11-09T00:00:00.000Z"

    async def test_unexpected_response_raises(self, api_client):
        with patch.object(api_client._session, "request") as mock_request:
            mock_response = AsyncMock()
            mock_response.json = AsyncMock(return_value={"unexpected": True})
            mock_response.status = 200
            mock_response.headers = {"content-type": "application/json"}
            mock_request.return_value.__aenter__.return_value = mock_response

            with pytest.raises(RuntimeError):
                await api_client.get_registry_data(
                    POD_ID, datetime(2025, 1, 1, tzinfo=UTC), datetime.now(UTC)
                )


class TestRegistryDeltas:
    def test_hour_aligned_reading_closes_previous_hour(self):
        # 00:00 local (Bratislava, CET) on 1 Nov = 23:00 UTC on 31 Oct
        bucket = SsdImsDataCoordinator._registry_bucket(
            datetime(2026, 10, 31, 23, tzinfo=UTC)
        )
        assert bucket == datetime(2026, 10, 31, 22, tzinfo=UTC)

    def test_ad_hoc_reading_belongs_to_its_own_hour(self):
        bucket = SsdImsDataCoordinator._registry_bucket(
            datetime(2026, 10, 24, 18, 21, 10, tzinfo=UTC)
        )
        assert bucket == datetime(2026, 10, 24, 18, tzinfo=UTC)

    def test_counters_become_deltas_including_mid_month_reading(self):
        readings = [
            _reading(datetime(2026, 10, 31, 23, tzinfo=UTC), 350.743, 5944.52),
            _reading(datetime(2026, 9, 30, 22, tzinfo=UTC), 329.492, 5725.716),
            _reading(datetime(2026, 10, 24, 18, 21, 10, tzinfo=UTC), 345.081, 5879.8),
        ]
        deltas = SsdImsDataCoordinator._registry_deltas(readings, "consumption_tariff1")
        assert [b for b, _ in deltas] == [
            datetime(2026, 10, 24, 18, tzinfo=UTC),
            datetime(2026, 10, 31, 22, tzinfo=UTC),
        ]
        assert deltas[0][1] == pytest.approx(345.081 - 329.492)
        assert deltas[1][1] == pytest.approx(350.743 - 345.081)

    def test_no_delta_across_meter_replacement(self):
        readings = [
            _reading(datetime(2026, 1, 31, 23, tzinfo=UTC), 100, 1000),
            _reading(datetime(2026, 2, 28, 23, tzinfo=UTC), 5, 50, serial="M2"),
            _reading(datetime(2026, 3, 31, 22, tzinfo=UTC), 15, 150, serial="M2"),
        ]
        deltas = SsdImsDataCoordinator._registry_deltas(readings, "consumption_tariff2")
        assert deltas == [(datetime(2026, 3, 31, 21, tzinfo=UTC), 100)]

    def test_reset_log_never_contains_meter_serials(self, caplog):
        readings = [
            _reading(datetime(2026, 1, 31, 23, tzinfo=UTC), 100, 1000, serial="S111"),
            _reading(datetime(2026, 2, 28, 23, tzinfo=UTC), 5, 50, serial="S222"),
        ]
        with caplog.at_level("INFO"):
            SsdImsDataCoordinator._registry_deltas(readings, "consumption_tariff1")
        assert "meter replaced" in caplog.text
        assert "S111" not in caplog.text
        assert "S222" not in caplog.text

    def test_counter_going_backwards_is_skipped(self):
        readings = [
            _reading(datetime(2026, 1, 31, 23, tzinfo=UTC), 100, 1000),
            _reading(datetime(2026, 2, 28, 23, tzinfo=UTC), 90, 1100),
        ]
        assert (
            SsdImsDataCoordinator._registry_deltas(readings, "consumption_tariff1")
            == []
        )

    def test_missing_values_are_ignored(self):
        readings = [
            _reading(datetime(2026, 1, 31, 23, tzinfo=UTC), 100, 1000),
            RegistryReading(
                serial_number="M1", reading_time=datetime(2026, 2, 28, 23, tzinfo=UTC)
            ),
            _reading(datetime(2026, 3, 31, 22, tzinfo=UTC), 130, 1300),
        ]
        deltas = SsdImsDataCoordinator._registry_deltas(readings, "consumption_tariff1")
        assert deltas == [(datetime(2026, 3, 31, 21, tzinfo=UTC), 30)]


def _make_coordinator(api_client, config, data=None):
    coordinator = SsdImsDataCoordinator.__new__(SsdImsDataCoordinator)
    coordinator.hass = MagicMock()
    # HA currency deliberately not EUR: costs must still be in EUR
    coordinator.hass.config.currency = "GBP"
    coordinator.api_client = api_client
    coordinator.config = config
    coordinator.entry = MagicMock()
    coordinator.pods = {POD_ID: MagicMock()}
    coordinator._last_successful_data_date = None
    coordinator._stats_lock = asyncio.Lock()
    coordinator._registry_lock = asyncio.Lock()
    coordinator._last_registry_fetch_date = None
    coordinator._registry_readings = {}
    coordinator._price_entities_watched = frozenset()
    coordinator._unsub_price_entities = None
    coordinator._reprice_requested = False
    coordinator._vt_hours_warned = set()
    coordinator.vt_hours_check = {}
    coordinator.data = data
    return coordinator


def _with_states(coordinator, states):
    """Let hass.states.get return the given entity states."""
    coordinator.hass.states.get.side_effect = lambda entity_id: (
        MagicMock(state=states[entity_id]) if entity_id in states else None
    )
    return coordinator


async def _run_executor(fn, *args, **kwargs):
    return fn(*args, **kwargs)


SEP = datetime(2026, 8, 31, 22, tzinfo=UTC)  # 1 Sep 00:00 local
OCT = datetime(2026, 9, 30, 22, tzinfo=UTC)  # 1 Oct 00:00 local
NOV = datetime(2026, 10, 31, 23, tzinfo=UTC)  # 1 Nov 00:00 local
READINGS = [_reading(SEP, 10, 100), _reading(OCT, 20, 210), _reading(NOV, 25, 300)]


async def _run_registry_update(
    coordinator, last_stats=None, today=date(2026, 11, 8), energy_rows=None
):
    """Run _update_registry with recorder access mocked; return (data, add mock).

    energy_rows are the hourly consumption statistics rows (start, sum) the
    recorder returns (none by default), or an exception it raises.
    """
    last_stats = last_stats or {}

    def fake_last_stats(hass, n, statistic_id, convert, types):
        return last_stats.get(statistic_id, {})

    def fake_stats(hass, start, end, ids, period, units, types):
        if isinstance(energy_rows, Exception):
            raise energy_rows
        return {statistic_id: energy_rows or [] for statistic_id in ids}

    all_pod_data: dict = {POD_ID: {}}
    with (
        patch(
            "custom_components.ssd_ims.coordinator.get_instance"
        ) as mock_get_instance,
        patch(
            "custom_components.ssd_ims.coordinator.get_last_statistics",
            side_effect=fake_last_stats,
        ),
        patch(
            "custom_components.ssd_ims.coordinator.statistics_during_period",
            side_effect=fake_stats,
        ),
        patch(
            "custom_components.ssd_ims.coordinator.async_add_external_statistics"
        ) as mock_add_stats,
    ):
        mock_instance = MagicMock()
        mock_instance.async_add_executor_job = AsyncMock(side_effect=_run_executor)
        mock_get_instance.return_value = mock_instance
        await coordinator._update_registry([POD_ID], all_pod_data, today)
    return all_pod_data, mock_add_stats


def _imported(mock_add_stats) -> dict[str, list[dict]]:
    return {
        call.args[1]["statistic_id"]: call.args[2]
        for call in mock_add_stats.call_args_list
    }


class TestRegistryImport:
    async def test_first_import_energy_and_cost(self):
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=READINGS)
        coordinator = _make_coordinator(
            client,
            {
                CONF_POD_NAME_MAPPING: {POD_ID: "Home"},
                CONF_PRICE_VT: 0.25,
                CONF_PRICE_NT: 0.1,
            },
        )

        data, mock_add_stats = await _run_registry_update(coordinator)
        imported = _imported(mock_add_stats)

        vt = imported["ssd_ims:home_consumption_vt"]
        assert [s["start"] for s in vt] == [
            datetime(2026, 9, 30, 21, tzinfo=UTC),
            datetime(2026, 10, 31, 22, tzinfo=UTC),
        ]
        assert [s["sum"] for s in vt] == [10, 15]
        assert [s["sum"] for s in imported["ssd_ims:home_consumption_nt"]] == [
            110,
            200,
        ]
        assert [s["sum"] for s in imported["ssd_ims:home_cost_vt"]] == [2.5, 3.75]
        assert [s["sum"] for s in imported["ssd_ims:home_cost_nt"]] == pytest.approx(
            [11.0, 20.0]
        )

        cost_meta = next(
            c.args[1]
            for c in mock_add_stats.call_args_list
            if c.args[1]["statistic_id"] == "ssd_ims:home_cost_vt"
        )
        assert cost_meta["unit_of_measurement"] == "EUR"
        assert cost_meta["unit_class"] is None

        registry = data[POD_ID]["registry"]
        assert registry["consumption_vt"] == 25
        assert registry["consumption_nt"] == 300
        assert registry["max_demand"] == 3.0
        assert registry["serial_number"] == "M1"
        assert coordinator._last_registry_fetch_date == date(2026, 11, 8)
        # Always requests the full history, so the first import is complete.
        assert client.get_registry_data.call_args.args[1] == REGISTRY_HISTORY_START

    async def test_prices_changed_during_the_fetch_are_used(self):
        """Imported buckets are never repriced, so the import must use the
        prices that are current once the portal has answered."""
        coordinator = _make_coordinator(MagicMock(), {CONF_PRICE_VT: 0.25})

        async def fetch(*args):
            coordinator.config = {CONF_PRICE_VT: 0.5}
            return READINGS

        coordinator.api_client.get_registry_data = AsyncMock(side_effect=fetch)

        _, mock_add_stats = await _run_registry_update(coordinator)

        cost_vt = _imported(mock_add_stats)[f"ssd_ims:{POD_ID.lower()}_cost_vt"]
        assert [s["sum"] for s in cost_vt] == [5.0, 7.5]

    async def test_no_cost_statistics_without_prices(self):
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=READINGS)
        coordinator = _make_coordinator(client, {})

        _, mock_add_stats = await _run_registry_update(coordinator)

        assert set(_imported(mock_add_stats)) == {
            f"ssd_ims:{POD_ID.lower()}_consumption_vt",
            f"ssd_ims:{POD_ID.lower()}_consumption_nt",
        }

    async def test_only_newer_deltas_are_appended_to_existing_sum(self):
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=READINGS)
        coordinator = _make_coordinator(
            client, {CONF_POD_NAME_MAPPING: {POD_ID: "Home"}}
        )
        last = {
            "ssd_ims:home_consumption_vt": {
                "ssd_ims:home_consumption_vt": [
                    {
                        "start": datetime(2026, 9, 30, 21, tzinfo=UTC).timestamp(),
                        "sum": 10.0,
                    }
                ]
            }
        }

        _, mock_add_stats = await _run_registry_update(coordinator, last_stats=last)
        vt = _imported(mock_add_stats)["ssd_ims:home_consumption_vt"]

        assert vt == [{"start": datetime(2026, 10, 31, 22, tzinfo=UTC), "sum": 15.0}]

    async def test_nothing_new_imports_nothing(self):
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=READINGS)
        coordinator = _make_coordinator(
            client, {CONF_POD_NAME_MAPPING: {POD_ID: "Home"}}
        )
        latest = {"start": datetime(2026, 10, 31, 22, tzinfo=UTC).timestamp(), "sum": 1}
        last = {
            sid: {sid: [latest]}
            for sid in ("ssd_ims:home_consumption_vt", "ssd_ims:home_consumption_nt")
        }

        _, mock_add_stats = await _run_registry_update(coordinator, last_stats=last)

        mock_add_stats.assert_not_called()

    async def test_fetched_once_per_day_and_previous_reading_carried_over(self):
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=READINGS)
        previous = {"consumption_vt": 1.0}
        coordinator = _make_coordinator(
            client, {}, data={POD_ID: {"registry": previous}}
        )
        coordinator._last_registry_fetch_date = date(2026, 11, 8)

        data, mock_add_stats = await _run_registry_update(coordinator)

        client.get_registry_data.assert_not_called()
        mock_add_stats.assert_not_called()
        assert data[POD_ID]["registry"] is previous

    async def test_fetch_error_keeps_previous_reading_and_retries(self):
        client = MagicMock()
        client.get_registry_data = AsyncMock(side_effect=RuntimeError("portal down"))
        previous = {"consumption_vt": 1.0}
        coordinator = _make_coordinator(
            client, {}, data={POD_ID: {"registry": previous}}
        )

        data, _ = await _run_registry_update(coordinator)

        assert data[POD_ID]["registry"] is previous
        assert coordinator._last_registry_fetch_date is None

    async def test_update_config_resets_registry_gate(self):
        coordinator = _make_coordinator(MagicMock(), {})
        coordinator.update_interval = None
        coordinator._last_registry_fetch_date = date(2026, 11, 8)

        await coordinator.update_config({CONF_PRICE_VT: 0.3})

        assert coordinator._last_registry_fetch_date is None


class TestBlendedPrice:
    PERIODS = SsdImsDataCoordinator._register_periods(
        [
            _reading(SEP, 10, 100),
            _reading(OCT, 20, 190),  # Sep: 10 VT / 90 NT -> 10 % VT
            _reading(NOV, 20, 290),  # Oct: 0 VT / 100 NT -> 0 % VT
        ]
    )

    def _price(self, hour_start):
        return SsdImsDataCoordinator._blended_price(
            self.PERIODS, hour_start, price_vt=1.0, price_nt=0.0
        )

    def test_periods_carry_vt_share(self):
        assert [p[2] for p in self.PERIODS] == [pytest.approx(0.1), 0.0]

    def test_hour_uses_its_periods_mix(self):
        assert self._price(datetime(2026, 9, 15, 10, tzinfo=UTC)) == pytest.approx(0.1)
        assert self._price(datetime(2026, 10, 15, 10, tzinfo=UTC)) == 0.0

    def test_hour_closed_by_reading_belongs_to_that_period(self):
        # 21:00-22:00 UTC on 30 Sep ends exactly at the 1 Oct 00:00 reading
        assert self._price(datetime(2026, 9, 30, 21, tzinfo=UTC)) == pytest.approx(0.1)
        assert self._price(datetime(2026, 9, 30, 22, tzinfo=UTC)) == 0.0

    def test_hours_outside_known_periods_use_nearest_mix(self):
        assert self._price(datetime(2026, 11, 5, 10, tzinfo=UTC)) == 0.0
        assert self._price(datetime(2026, 8, 1, 10, tzinfo=UTC)) == pytest.approx(0.1)

    def test_period_without_consumption_falls_back_to_earlier_mix(self):
        periods = SsdImsDataCoordinator._register_periods(
            [_reading(SEP, 10, 100), _reading(OCT, 20, 190), _reading(NOV, 20, 190)]
        )
        assert periods[1][2] is None
        price = SsdImsDataCoordinator._blended_price(
            periods, datetime(2026, 10, 15, tzinfo=UTC), 1.0, 0.0
        )
        assert price == pytest.approx(0.1)

    def test_meter_replacement_period_is_skipped(self):
        periods = SsdImsDataCoordinator._register_periods(
            [_reading(SEP, 10, 100), _reading(OCT, 1, 5, serial="M2")]
        )
        assert periods == []


def _single_rate_reading(
    when: datetime, total: float, tariff1: bool = True
) -> RegistryReading:
    """A reading of a single-rate (1T) meter: no NT register."""
    return RegistryReading(
        serial_number="M1",
        reading_time=when,
        consumption_total=total,
        consumption_tariff1=total if tariff1 else None,
        consumption_tariff2=None,
    )


SINGLE_RATE_READINGS = [
    _single_rate_reading(SEP, 1000),
    _single_rate_reading(OCT, 1300),
    _single_rate_reading(NOV, 1700),
]


class TestSingleRateMeter:
    """A 1T meter (D1/D2) has no NT register: everything it measures is VT."""

    def test_reading_without_nt_register_counts_as_vt(self):
        periods = SsdImsDataCoordinator._register_periods(SINGLE_RATE_READINGS)
        assert periods == [
            RegisterPeriod(SEP, OCT, 1.0, 300, 300),
            RegisterPeriod(OCT, NOV, 1.0, 400, 400),
        ]

    def test_total_register_alone_counts_as_vt(self):
        only_total = [
            _single_rate_reading(SEP, 1000, tariff1=False),
            _single_rate_reading(OCT, 1300, tariff1=False),
        ]
        periods = SsdImsDataCoordinator._register_periods(only_total)
        assert periods == [RegisterPeriod(SEP, OCT, 1.0, 300, 300)]

    def test_reading_without_any_register_is_skipped(self):
        empty = RegistryReading(serial_number="M1", reading_time=OCT)
        periods = SsdImsDataCoordinator._register_periods(
            [_single_rate_reading(SEP, 1000), empty, _single_rate_reading(NOV, 1700)]
        )
        assert periods == [RegisterPeriod(SEP, NOV, 1.0, 700, 700)]

    async def test_hourly_costs_are_imported(self):
        """Regression: a single-rate meter got no actual_consumption_cost."""
        from homeassistant.core import CoreState

        coordinator = _with_states(
            _make_coordinator(
                MagicMock(), {CONF_PRICE_VT_ENTITY: "sensor.price"}, data={}
            ),
            {"sensor.price": "0.2"},
        )
        coordinator.hass.state = CoreState.running
        coordinator._registry_readings = {POD_ID: SINGLE_RATE_READINGS}
        coordinator._pod_price_histories = AsyncMock(
            return_value=(PriceHistory(0.2), None)
        )
        coordinator._import_hourly_costs = AsyncMock()
        recorder = MagicMock()
        recorder.async_block_till_done = AsyncMock()
        with patch(
            "custom_components.ssd_ims.coordinator.get_instance",
            return_value=recorder,
        ):
            await coordinator._update_hourly_costs([POD_ID])

        coordinator._import_hourly_costs.assert_awaited_once()
        args = coordinator._import_hourly_costs.await_args.args
        assert args[3] == SsdImsDataCoordinator._register_periods(SINGLE_RATE_READINGS)
        assert args[-2:] == (PriceHistory(0.2), PriceHistory(0.2))

    def test_each_hour_is_priced_with_its_own_price(self):
        """With VT share 1, an hour's price is the VT price valid then."""
        periods = SsdImsDataCoordinator._register_periods(SINGLE_RATE_READINGS)
        night = datetime(2026, 9, 15, 1, tzinfo=UTC)
        morning = datetime(2026, 9, 15, 5, tzinfo=UTC)
        prices = PriceHistory(0.22, [(night, 0.12), (morning, 0.22)])
        assert [
            SsdImsDataCoordinator._blended_price(
                periods, hour, prices.at(hour), prices.at(hour)
            )
            for hour in (night, morning)
        ] == [0.12, 0.22]


class TestHourlyCostStartupGuard:
    async def test_first_refresh_never_waits_for_the_recorder(self):
        """Waiting for the recorder during the setup refresh deadlocks Home
        Assistant's startup (the recorder only commits once startup is done)."""
        coordinator = _make_coordinator(
            MagicMock(), {CONF_PRICE_VT: 0.3, CONF_PRICE_NT: 0.1}, data=None
        )
        with patch(
            "custom_components.ssd_ims.coordinator.get_instance"
        ) as mock_get_instance:
            await coordinator._update_hourly_costs([POD_ID])
        mock_get_instance.assert_not_called()

    async def test_not_running_yet_never_waits_for_the_recorder(self):
        from homeassistant.core import CoreState

        coordinator = _make_coordinator(
            MagicMock(), {CONF_PRICE_VT: 0.3, CONF_PRICE_NT: 0.1}, data={}
        )
        coordinator.hass.state = CoreState.starting
        with patch(
            "custom_components.ssd_ims.coordinator.get_instance"
        ) as mock_get_instance:
            await coordinator._update_hourly_costs([POD_ID])
        mock_get_instance.assert_not_called()


class TestHourlyCostSinglePrice:
    async def _run(self, config):
        from homeassistant.core import CoreState

        coordinator = _make_coordinator(MagicMock(), config, data={})
        coordinator.hass.state = CoreState.running
        coordinator._registry_readings = {POD_ID: READINGS}
        coordinator._import_hourly_costs = AsyncMock()
        recorder = MagicMock()
        recorder.async_block_till_done = AsyncMock()
        with patch(
            "custom_components.ssd_ims.coordinator.get_instance",
            return_value=recorder,
        ):
            await coordinator._update_hourly_costs([POD_ID])
        return coordinator._import_hourly_costs

    async def test_vt_price_alone_prices_all_consumption(self):
        """Single-rate tariffs (D1/D2) only have one price."""
        import_costs = await self._run({CONF_PRICE_VT: 0.3})
        import_costs.assert_awaited_once()
        assert import_costs.await_args.args[-2:] == (
            PriceHistory(0.3),
            PriceHistory(0.3),
        )

    async def test_both_prices_are_used_as_given(self):
        import_costs = await self._run({CONF_PRICE_VT: 0.3, CONF_PRICE_NT: 0.1})
        assert import_costs.await_args.args[-2:] == (
            PriceHistory(0.3),
            PriceHistory(0.1),
        )

    async def test_nt_price_alone_imports_no_hourly_cost(self):
        import_costs = await self._run({CONF_PRICE_NT: 0.1})
        import_costs.assert_not_awaited()


ENTITIES = {CONF_PRICE_VT_ENTITY: "sensor.vt", CONF_PRICE_NT_ENTITY: "sensor.nt"}


class TestPriceEntities:
    """Prices from entities chosen in the options."""

    def test_entities_win_over_fixed_prices(self):
        """A price entity replaces the fixed price of its tariff."""
        coordinator = _with_states(
            _make_coordinator(
                MagicMock(), {CONF_PRICE_VT: 0.3, CONF_PRICE_NT: 0.2, **ENTITIES}
            ),
            {"sensor.vt": "0.250211", "sensor.nt": "0.137649"},
        )
        assert coordinator._pod_prices(POD_ID) == (0.250211, 0.137649)

    def test_entity_for_one_tariff_only(self):
        """The other tariff keeps its fixed price."""
        coordinator = _with_states(
            _make_coordinator(
                MagicMock(),
                {
                    CONF_PRICE_VT: 0.3,
                    CONF_PRICE_NT: 0.2,
                    CONF_PRICE_VT_ENTITY: "sensor.vt",
                },
            ),
            {"sensor.vt": "0.25"},
        )
        assert coordinator._pod_prices(POD_ID) == (0.25, 0.2)

    def test_single_rate_entity(self):
        """Only a VT entity: single-rate, NT stays empty."""
        coordinator = _with_states(
            _make_coordinator(MagicMock(), {CONF_PRICE_VT_ENTITY: "sensor.vt"}),
            {"sensor.vt": "0.2"},
        )
        assert coordinator._pod_prices(POD_ID) == (0.2, None)

    @pytest.mark.parametrize(
        "states",
        [{"sensor.vt": "unavailable", "sensor.nt": "0.1"}, {"sensor.vt": "0.25"}],
    )
    def test_entity_without_value_is_no_price(self, states):
        """No stale fixed price, and night consumption never at the VT price."""
        coordinator = _with_states(
            _make_coordinator(MagicMock(), {CONF_PRICE_VT: 0.3, **ENTITIES}), states
        )
        assert coordinator._pod_prices(POD_ID) == (None, None)

    async def test_entity_prices_are_used_for_register_costs(self):
        """Monthly costs use the entity prices too."""
        coordinator = _with_states(
            _make_coordinator(MagicMock(), dict(ENTITIES)),
            {"sensor.vt": "0.5", "sensor.nt": "0.1"},
        )
        coordinator.api_client.get_registry_data = AsyncMock(return_value=READINGS)

        _, mock_add_stats = await _run_registry_update(coordinator)

        imported = _imported(mock_add_stats)
        assert [s["sum"] for s in imported[f"ssd_ims:{POD_ID.lower()}_cost_vt"]] == [
            5.0,
            7.5,
        ]


def _state_event(old, new):
    return MagicMock(
        data={
            "old_state": None if old is None else MagicMock(state=old),
            "new_state": None if new is None else MagicMock(state=new),
        }
    )


class TestPriceEntityChanges:
    """A changed price entity reprices without new portal requests."""

    def _coordinator(self, config=None):
        """Coordinator whose refresh requests are recorded."""
        coordinator = _make_coordinator(MagicMock(), config or {}, data={POD_ID: {}})
        coordinator.async_request_refresh = MagicMock()
        return coordinator

    @pytest.mark.parametrize(
        ("old", "new"), [(None, "0.25"), ("unavailable", "0.25"), ("0.25", "0.26")]
    )
    def test_new_numeric_price_requests_a_reprice(self, old, new):
        """A price that appears or changes requests a repricing refresh."""
        coordinator = self._coordinator()
        coordinator._async_price_entity_changed(_state_event(old, new))
        assert coordinator._reprice_requested
        coordinator.hass.async_create_task.assert_called_once()

    @pytest.mark.parametrize(
        ("old", "new"), [("0.25", "0.25"), ("0.25", "unavailable"), ("0.25", None)]
    )
    def test_no_new_price_requests_nothing(self, old, new):
        """Unchanged or missing prices don't reprice."""
        coordinator = self._coordinator()
        coordinator._async_price_entity_changed(_state_event(old, new))
        assert not coordinator._reprice_requested
        coordinator.hass.async_create_task.assert_not_called()

    async def test_reprice_runs_despite_the_daily_gate(self):
        """The gate skips portal requests, not the repricing."""
        coordinator = self._coordinator()
        coordinator._reprice_requested = True
        coordinator._async_reprice = AsyncMock()
        with patch(
            "custom_components.ssd_ims.coordinator.dt_util.now",
            return_value=datetime(2026, 11, 8, 12, tzinfo=UTC),
        ):
            coordinator._last_successful_data_date = date(2026, 11, 8)
            assert await coordinator._async_update_data() == {POD_ID: {}}
        coordinator._async_reprice.assert_awaited_once()
        coordinator.api_client.get_registry_data.assert_not_called()

    async def test_reprice_imports_register_costs_from_cached_readings(self):
        """Monthly costs skipped while the price was unknown get imported."""
        coordinator = self._coordinator({CONF_PRICE_VT: 0.5, CONF_PRICE_NT: 0.1})
        coordinator._registry_readings = {POD_ID: READINGS}
        coordinator._update_hourly_costs = AsyncMock()
        with (
            patch(
                "custom_components.ssd_ims.coordinator.get_instance"
            ) as mock_get_instance,
            patch(
                "custom_components.ssd_ims.coordinator.get_last_statistics",
                return_value={},
            ),
            patch(
                "custom_components.ssd_ims.coordinator.async_add_external_statistics"
            ) as mock_add_stats,
        ):
            mock_instance = MagicMock()
            mock_instance.async_add_executor_job = AsyncMock(side_effect=_run_executor)
            mock_get_instance.return_value = mock_instance
            await coordinator._async_reprice()

        imported = _imported(mock_add_stats)
        assert [s["sum"] for s in imported[f"ssd_ims:{POD_ID.lower()}_cost_vt"]] == [
            5.0,
            7.5,
        ]
        coordinator._update_hourly_costs.assert_awaited_once_with([POD_ID])
        assert not coordinator._reprice_requested
        coordinator.api_client.get_registry_data.assert_not_called()

    def test_watches_the_configured_entities(self):
        """Subscribes once per set of entities, resubscribes on change."""
        coordinator = self._coordinator({CONF_PRICE_VT_ENTITY: "sensor.vt"})
        unsubs = [MagicMock(), MagicMock()]
        with patch(
            "custom_components.ssd_ims.coordinator.async_track_state_change_event",
            side_effect=unsubs,
        ) as mock_track:
            coordinator._watch_price_entities()
            coordinator._watch_price_entities()
            assert mock_track.call_count == 1
            assert mock_track.call_args.args[1] == ["sensor.vt"]

            coordinator.config = dict(ENTITIES)
            coordinator._watch_price_entities()
            unsubs[0].assert_called_once()
            assert sorted(mock_track.call_args.args[1]) == ["sensor.nt", "sensor.vt"]

        coordinator.async_unwatch_price_entities()
        unsubs[1].assert_called_once()

    def test_no_entities_watches_nothing(self):
        """Fixed prices only: nothing to watch."""
        coordinator = self._coordinator({CONF_PRICE_VT: 0.3})
        with patch(
            "custom_components.ssd_ims.coordinator.async_track_state_change_event"
        ) as mock_track:
            coordinator._watch_price_entities()
        mock_track.assert_not_called()


H0 = datetime(2026, 11, 1, 0, tzinfo=UTC)


class TestPriceHistory:
    """A price applies from the hour it changed, never retroactively."""

    def test_without_history_the_current_price_applies_everywhere(self):
        """Fixed prices from the options."""
        history = PriceHistory(0.3)
        assert history.at(H0) == history.at(H0 + timedelta(days=400)) == 0.3

    def test_price_applies_from_its_hour_until_the_next_change(self):
        """Hours between known values keep the previous value."""
        history = PriceHistory(0.2, [(H0 + timedelta(hours=5), 0.2), (H0, 0.1)])
        assert history.at(H0) == 0.1
        assert history.at(H0 + timedelta(hours=4, minutes=59)) == 0.1
        assert history.at(H0 + timedelta(hours=5)) == 0.2
        assert history.at(H0 + timedelta(days=30)) == 0.2

    def test_hours_before_the_history_use_the_first_known_price(self):
        """The price entity didn't exist yet: best guess is its first value."""
        history = PriceHistory(0.2, [(H0, 0.1)])
        assert history.at(H0 - timedelta(days=60)) == 0.1

    def test_only_a_price_with_history_can_change(self):
        assert not PriceHistory(0.2).has_history
        assert PriceHistory(0.2, [(H0, 0.1)]).has_history

    def test_mean_is_weighted_by_the_energy_of_each_hour(self):
        history = PriceHistory(0.5, [(H0, 0.1), (H0 + timedelta(hours=1), 0.5)])
        hours = [(H0, 1.0), (H0 + timedelta(hours=1), 3.0)]
        assert history.weighted_mean(hours) == pytest.approx(0.4)

    def test_mean_of_hours_without_energy_is_unknown(self):
        history = PriceHistory(0.5, [(H0, 0.1)])
        assert history.weighted_mean([]) is None
        assert history.weighted_mean([(H0, 0.0)]) is None


class TestPriceEntityHistory:
    """Entity prices are read hour by hour from long-term statistics."""

    async def _histories(self, config, states, means):
        """Run _pod_price_histories with the given options and statistics."""
        coordinator = _with_states(_make_coordinator(MagicMock(), config), states)
        recorder = MagicMock()
        recorder.async_add_executor_job = AsyncMock(side_effect=_run_executor)
        with (
            patch(
                "custom_components.ssd_ims.coordinator.get_instance",
                return_value=recorder,
            ),
            patch(
                "custom_components.ssd_ims.coordinator.statistics_during_period",
                return_value=means,
            ) as mock_stats,
        ):
            result = await coordinator._pod_price_histories(POD_ID)
        return result, mock_stats

    async def test_two_rate_histories(self):
        """VT and NT each follow their own entity's hourly mean."""
        (vt, nt), mock_stats = await self._histories(
            dict(ENTITIES),
            {"sensor.vt": "0.25", "sensor.nt": "0.14"},
            {
                "sensor.vt": [
                    {"start": H0.timestamp(), "mean": 0.3},
                    {"start": (H0 + timedelta(hours=1)).timestamp(), "mean": 0.25},
                ],
                "sensor.nt": [{"start": H0, "mean": 0.14}],
            },
        )
        assert vt.at(H0) == 0.3
        assert vt.at(H0 + timedelta(hours=2)) == 0.25
        assert nt.at(H0 + timedelta(hours=2)) == 0.14
        assert mock_stats.call_args.args[3] == {"sensor.vt", "sensor.nt"}
        assert mock_stats.call_args.args[6] == {"mean"}

    async def test_fixed_price_of_the_other_tariff_has_no_history(self):
        """Only the entity's tariff is read from the statistics."""
        (vt, nt), mock_stats = await self._histories(
            {CONF_PRICE_VT_ENTITY: "sensor.vt", CONF_PRICE_NT: 0.1},
            {"sensor.vt": "0.21"},
            {"sensor.vt": [{"start": H0, "mean": 0.2}]},
        )
        assert vt.at(H0) == 0.2
        assert vt.current == 0.21
        assert nt == PriceHistory(0.1)
        assert mock_stats.call_args.args[3] == {"sensor.vt"}

    async def test_without_recorded_history_the_current_price_applies(self):
        """An entity without statistics (e.g. an input_number) is constant."""
        (vt, nt), _ = await self._histories(
            dict(ENTITIES), {"sensor.vt": "0.25", "sensor.nt": "0.14"}, {}
        )
        assert vt == PriceHistory(0.25)
        assert nt == PriceHistory(0.14)

    async def test_fixed_prices_have_no_history(self):
        """Without entities the statistics aren't queried at all."""
        coordinator = _make_coordinator(
            MagicMock(), {CONF_PRICE_VT: 0.3, CONF_PRICE_NT: 0.1}
        )
        with patch(
            "custom_components.ssd_ims.coordinator.statistics_during_period"
        ) as mock_stats:
            vt, nt = await coordinator._pod_price_histories(POD_ID)
        assert (vt, nt) == (PriceHistory(0.3), PriceHistory(0.1))
        mock_stats.assert_not_called()


class TestHourlyCostsWithPriceHistory:
    """Each hour is costed with the price valid at that hour."""

    async def test_price_change_applies_only_from_its_hour(self):
        """Hours before the change keep the old price, even when recomputed."""
        coordinator = _make_coordinator(MagicMock(), {})
        # One register period covering everything, all VT
        periods = [
            RegisterPeriod(H0 - timedelta(days=1), H0 + timedelta(days=1), 1.0, 1, 1)
        ]
        energy_rows = [
            {"start": H0 + timedelta(hours=h), "sum": float(h + 1)} for h in range(4)
        ]

        def fake_stats(hass, start, end, ids, period, units, types):
            return {"ssd_ims:home_actual_consumption": energy_rows}

        recorder = MagicMock()
        recorder.async_add_executor_job = AsyncMock(side_effect=_run_executor)
        with (
            patch(
                "custom_components.ssd_ims.coordinator.get_instance",
                return_value=recorder,
            ),
            patch(
                "custom_components.ssd_ims.coordinator.get_last_statistics",
                return_value={},
            ),
            patch(
                "custom_components.ssd_ims.coordinator.statistics_during_period",
                side_effect=fake_stats,
            ),
            patch(
                "custom_components.ssd_ims.coordinator.async_add_external_statistics"
            ) as mock_add_stats,
        ):
            await coordinator._import_hourly_costs(
                "ssd_ims:home_actual_consumption",
                "ssd_ims:home_actual_consumption_cost",
                "Home Actual Consumption Cost",
                periods,
                PriceHistory(0.5, [(H0, 0.1), (H0 + timedelta(hours=2), 0.5)]),
                PriceHistory(0.05),
            )

        sums = [row["sum"] for row in mock_add_stats.call_args.args[2]]
        # 1 kWh per hour: 0.1, 0.1, then 0.5, 0.5
        assert sums == pytest.approx([0.1, 0.2, 0.7, 1.2])

    async def test_register_costs_use_the_price_at_each_month(self):
        """Monthly costs: each bucket priced with the price valid then."""
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=READINGS)
        coordinator = _make_coordinator(client, {})
        october = datetime(2026, 10, 15, tzinfo=UTC)
        coordinator._pod_price_histories = AsyncMock(
            return_value=(
                PriceHistory(0.5, [(SEP, 0.25), (october, 0.5)]),
                PriceHistory(0.1),
            )
        )

        _, mock_add_stats = await _run_registry_update(coordinator)

        cost_vt = _imported(mock_add_stats)[f"ssd_ims:{POD_ID.lower()}_cost_vt"]
        # September bucket (10 kWh) at 0.25, October bucket (5 kWh) at 0.5
        assert [s["sum"] for s in cost_vt] == [2.5, 5.0]


def _energy_rows(start: datetime, kwh: list[float]) -> list[dict]:
    """Hourly consumption statistics rows (cumulative sums) from start on."""
    rows, total = [], 0.0
    for i, value in enumerate(kwh):
        total += value
        rows.append({"start": start + timedelta(hours=i), "sum": total})
    return rows


class TestRegisterCostsWithHourlyPrices:
    """A price that changes from hour to hour (e.g. a supplier's time-of-use
    price) prices each register period with the mean over its hours, weighted
    by their consumption, instead of the price of its closing hour."""

    def test_spans_carry_the_readings_each_delta_runs_between(self):
        spans = SsdImsDataCoordinator._registry_spans(READINGS, "consumption_tariff1")
        assert spans == [
            (OCT - timedelta(hours=1), 10, SEP, OCT),
            (NOV - timedelta(hours=1), 5, OCT, NOV),
        ]

    async def test_period_is_priced_with_its_consumption_weighted_mean(self):
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=READINGS)
        coordinator = _make_coordinator(
            client, {CONF_POD_NAME_MAPPING: {POD_ID: "Home"}}
        )
        second = SEP + timedelta(hours=1)
        coordinator._pod_price_histories = AsyncMock(
            return_value=(
                PriceHistory(0.5, [(SEP, 0.1), (second, 0.5)]),
                PriceHistory(0.05),
            )
        )

        # September: 1 kWh at 0.1, then 3 kWh at 0.5; no hours in October.
        _, mock_add_stats = await _run_registry_update(
            coordinator, energy_rows=_energy_rows(SEP, [1.0, 3.0])
        )

        imported = _imported(mock_add_stats)
        cost_vt = [s["sum"] for s in imported["ssd_ims:home_cost_vt"]]
        # Sep: 10 kWh x 0.4 (mean weighted 1:3); Oct: 5 kWh x 0.5 (no hourly
        # data, so the price at its closing hour)
        assert cost_vt == pytest.approx([4.0, 6.5])
        cost_nt = [s["sum"] for s in imported["ssd_ims:home_cost_nt"]]
        assert cost_nt == pytest.approx([110 * 0.05, 200 * 0.05])

    async def test_fixed_prices_never_read_the_hourly_consumption(self):
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=READINGS)
        coordinator = _make_coordinator(
            client, {CONF_PRICE_VT: 0.25, CONF_PRICE_NT: 0.1}
        )
        coordinator._hourly_consumption = AsyncMock()

        _, mock_add_stats = await _run_registry_update(coordinator)

        coordinator._hourly_consumption.assert_not_awaited()
        cost_vt = _imported(mock_add_stats)[f"ssd_ims:{POD_ID.lower()}_cost_vt"]
        assert [s["sum"] for s in cost_vt] == [2.5, 3.75]

    async def test_confirmed_vt_hours_price_each_register_with_its_own_hours(self):
        """VT register: the VT hours only; NT register: the other hours."""
        t0 = datetime(2026, 9, 14, 22, tzinfo=UTC)  # 15 Sep 00:00 Slovak time
        readings = [_reading(t0, 0, 0), _reading(t0 + timedelta(hours=4), 2, 2)]
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=readings)
        coordinator = _make_coordinator(
            client,
            {
                CONF_POD_NAME_MAPPING: {POD_ID: "Home"},
                CONF_VT_HOURS: {POD_ID: "00:00-02:00"},
            },
        )
        hour = [t0 + timedelta(hours=i) for i in range(4)]
        coordinator._pod_price_histories = AsyncMock(
            return_value=(
                PriceHistory(0.9, [(hour[0], 0.1), (hour[1], 0.3), (hour[2], 0.9)]),
                PriceHistory(0.15, [(hour[0], 0.05), (hour[2], 0.15)]),
            )
        )

        # 1 kWh every hour: 2 kWh in the VT hours (00-02), as the VT register
        _, mock_add_stats = await _run_registry_update(
            coordinator, energy_rows=_energy_rows(t0, [1.0] * 4)
        )

        imported = _imported(mock_add_stats)
        # VT: 2 kWh x (0.1 + 0.3) / 2; NT: 2 kWh x 0.15
        assert [s["sum"] for s in imported["ssd_ims:home_cost_vt"]] == pytest.approx(
            [0.4]
        )
        assert [s["sum"] for s in imported["ssd_ims:home_cost_nt"]] == pytest.approx(
            [0.3]
        )

    async def test_unreadable_consumption_falls_back_to_the_closing_price(self):
        client = MagicMock()
        client.get_registry_data = AsyncMock(return_value=READINGS)
        coordinator = _make_coordinator(client, {})
        coordinator._pod_price_histories = AsyncMock(
            return_value=(PriceHistory(0.5, [(SEP, 0.25)]), PriceHistory(0.1))
        )

        _, mock_add_stats = await _run_registry_update(
            coordinator, energy_rows=RuntimeError("recorder unavailable")
        )

        cost_vt = _imported(mock_add_stats)[f"ssd_ims:{POD_ID.lower()}_cost_vt"]
        assert [s["sum"] for s in cost_vt] == [2.5, 3.75]
