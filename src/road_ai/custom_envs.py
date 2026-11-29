"""Drobne rozszerzenia highway-env dla scenariuszy opisanych w raporcie."""

from typing import Any

from highway_env.envs.exit_env import ExitEnv
from highway_env.envs.merge_env import MergeGenericEnv


class ConfigurableMergeEnv(MergeGenericEnv):
    """MergeEnv z kontrolowanym pojazdem startującym na pasie rozbiegowym."""

    def _make_vehicles(self) -> None:
        super()._make_vehicles()

        road = self.road
        road.vehicles.remove(self.vehicle)
        ramp_traffic = next(
            vehicle
            for vehicle in road.vehicles
            if vehicle.lane_index[:2] == ("j", "k")
        )
        road.vehicles.remove(ramp_traffic)

        ramp_lane = road.network.get_lane(("j", "k", 0))
        start_position = 30.0
        self.vehicle = self.action_type.vehicle_class(
            road,
            ramp_lane.position(start_position, 0.0),
            ramp_lane.heading_at(start_position),
            speed=20.0,
        )
        road.vehicles.append(self.vehicle)

        self.merge_zone_end = (
            self.config["before_merge_length"]
            + self.config["converge_merge_length"]
            + self.config["parallel_merge_length"]
        )

    def _is_successful_merge(self) -> bool:
        if self.vehicle.crashed:
            return False

        for lane_id in range(self.config["lanes_count"]):
            lane = self.road.network.get_lane(("b", "c", lane_id))
            longitudinal, lateral = lane.local_coordinates(self.vehicle.position)
            if (
                0 <= longitudinal < lane.length
                and abs(lateral) <= lane.width_at(longitudinal) / 2
            ):
                return True
        return False

    def _rewards(self, action: int) -> dict[str, float]:
        merged = self._is_successful_merge()
        missed_merge = (
            self.vehicle.position[0] >= self.merge_zone_end
            and not merged
            and not self.vehicle.crashed
        )
        return {
            "merge_success": float(merged),
            "collision_penalty": -float(self.vehicle.crashed),
            "missed_merge_penalty": -float(missed_merge),
        }

    def _reward(self, action: int) -> float:
        return sum(self._rewards(action).values())

    def _is_terminated(self) -> bool:
        return (
            self.vehicle.crashed
            or self._is_successful_merge()
            or self.vehicle.position[0] >= self.merge_zone_end
        )

    def _info(self, obs: Any, action: int | None = None) -> dict[str, Any]:
        info = super()._info(obs, action)
        info["is_success"] = self._is_successful_merge()
        return info


class ConfigurableExitEnv(ExitEnv):
    """ExitEnv z długością odcinka zjazdu ustawianą przez konfigurację."""

    def _create_road(
        self,
        road_length: int = 1000,
        exit_position: int = 400,
        exit_length: int = 100,
    ) -> None:
        super()._create_road(
            road_length=self.config.get("road_length", road_length),
            exit_position=self.config.get("exit_position", exit_position),
            exit_length=self.config.get("exit_length", exit_length),
        )
