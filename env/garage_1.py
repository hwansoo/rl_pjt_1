import gymnasium as gym
import random
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
import time

# 한 스텝 당 하나의 틱을 처리
TICK = 1  # 각 step() 호출이 1틱을 의미
SLEEP_TIME = 0.001  # 시각화를 위한 sleep 시간 (초 단위)
MAX_CAR = 100


class Car:
    def __init__(self, id):
        self.id = id
        self.size = round(random.uniform(3.0, 5.0), 2)
        self.year = random.randint(10, 25)
        self.damage = round(random.uniform(0.0, 1.0), 2)
        # 인내도는 틱 단위
        self.patience = 30

    def __repr__(self):
        return (
            f"Car(id={self.id}, size={self.size}, "
            f"year={self.year}, damage={self.damage}, pat={self.patience})"
        )


class GarageEnv_1(gym.Env):
    def __init__(self, debug=True, seed=None):
        super().__init__()
        self.debug = debug

        # 시뮬레이션 파라미터
        self.max_waiting = 3
        self.total_cars_created = 0
        self.car_id_counter = 0
        self.success_count = 0
        self.removed_count = 0

        # 대기 공간 및 정비소 상태
        self.waiting_area = []  # List[Car]
        self.car_patience = {}  # {car.id: patience}
        self.repair_status = {
            "A": None,
            "B": None,
            "C": None,
        }  # {station: (car, 남은 틱, 할당 틱)}

        # 시간 추적
        self.current_time = 0  # 틱 단위 누적 시간
        self.arrival_timer = random.randint(0, 30)  # 다음 배치 도착까지 남은 틱

        # 액션/관측 공간
        self.action_space = spaces.Discrete(self.max_waiting * 3 + 1)

        # TODO : observation space 사이즈 정의 및 정규화 필요
        ############################ 필요시 아래 구역을 고치세요 ################################
        obs_dim = 4 * self.max_waiting + 3
        low = np.zeros(obs_dim, dtype=np.float32)
        high = np.ones(obs_dim, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        ###################################################################################

        if seed is not None:
            self.seed(seed)

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        random.seed(seed)
        return [seed]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if self.debug:
            print("\n--- Simulation reset ---")

        # 내부 상태 초기화
        self.total_cars_created = 0
        self.car_id_counter = 0
        self.success_count = 0
        self.removed_count = 0
        self.waiting_area.clear()
        self.car_patience.clear()
        self.repair_status = {"A": None, "B": None, "C": None}
        self.current_time = 0
        self.arrival_timer = random.randint(0, 30)
        return self.get_observation(), {}

    def step(self, action):
        reward = 0.0

        # TODO : Reward에 대한 정의 필요
        ############################ 필요시 아래 구역을 고치세요 ################################
        # 1) 액션 처리: 할당 시 보상 강화
        if action != 0:
            idx = (action - 1) // 3
            station_idx = (action - 1) % 3
            station = ["A", "B", "C"][station_idx]
            if idx < len(self.waiting_area):
                car = self.waiting_area[idx]
                # 이미 점유된 스테이션인 경우 패널티
                if self.repair_status[station] is not None:
                    reward -= 5
                    if self.debug:
                        print(
                            f"[tick {self.current_time}] \033[91m!! Invalid assign: station {station} occupied\033[0m"
                        )
                else:
                    repair_time = self.get_repair_time(
                        car, station
                    )  # 이 문제의 경우 20-25
                    reward += 5.0  # 할당시 보상
                    self.repair_status[station] = (car, repair_time, repair_time)
                    self.waiting_area.pop(idx)
                    del self.car_patience[car.id]
                    if self.debug:
                        print(
                            f"[tick {self.current_time}] \033[96m-> Assigned {car} to {station} (t={repair_time} ticks) \033[0m"
                        )

        # 2) 도착 타이머 감소 및 배치 생성
        self.arrival_timer -= 1
        if self.arrival_timer <= 0:
            if len(self.waiting_area) < self.max_waiting:
                self._spawn_batch()
            self.arrival_timer = random.randint(0, 30)

        # 3) 인내도 감소 및 만료 처리 (기존대로)
        for cid in list(self.car_patience):
            self.car_patience[cid] -= 1
            if self.car_patience[cid] <= 0:
                self._remove_car(cid)
                reward -= 50  # 기본 제공 reward, 수치 조정 가능
                if self.debug:
                    print(
                        f"[tick {self.current_time}] \033[35m-- Car {cid} patience expired, removed\033[0m"
                    )

        # 4) 정비소 상태 업데이트 (기존대로)
        for st, status in list(self.repair_status.items()):
            if status is not None:
                car, rem, assigned = status
                rem -= 1
                if rem <= 0:
                    self._finish_repair(st)
                    reward += 20  # 보상 10 증가
                else:
                    self.repair_status[st] = (car, rem, assigned)

        for st in ["A", "B", "C"]:
            if self.repair_status[st] is None and not self.waiting_area:
                reward -= 1.0  # 페널티

        # 5) 시간 갱신 및 반환
        self.current_time += 1
        obs = self.get_observation()
        done = (
            self.total_cars_created >= MAX_CAR
            and not self.waiting_area
            and all(s is None for s in self.repair_status.values())
        )

        ###################################################################################

        info = {"serviced": self.success_count, "removed": self.removed_count}
        return obs, reward, done, False, info

    def get_observation(self):
        vec = []

        # TODO : Observation vector에 대한 정의 필요
        ############################ 필요시 아래 구역을 고치세요 ################################
        for i in range(self.max_waiting):
            if i < len(self.waiting_area):
                car = self.waiting_area[i]
                vec.extend(
                    [
                        car.size / 5.0,
                        car.year / 30.0,
                        car.damage,
                        self.car_patience[car.id] / 30.0,
                    ]
                )
            else:
                vec.extend([0, 0, 0, 0])

        # Repair stations
        for st in ["A", "B", "C"]:
            if self.repair_status[st] is not None:
                _, rem, _ = self.repair_status[st]
                vec.append(rem / 25.0)
            else:
                vec.append(0.0)
        ###################################################################################
        return np.array(vec, dtype=np.float32)

    def _spawn_batch(self):
        # 새로운 차를 도착하게 만든다. (대기 공간을 가득 채운다)
        slots = self.max_waiting - len(self.waiting_area)
        if slots <= 0:
            return
        batch = random.randint(1, slots)
        batch = min(batch, MAX_CAR - self.total_cars_created)
        for _ in range(batch):
            car = Car(self.car_id_counter)
            self.waiting_area.append(car)
            self.car_patience[car.id] = car.patience
            self.total_cars_created += 1
            self.car_id_counter += 1
            if self.debug:
                print(
                    f"[tick {self.current_time}] \033[93m+ Car arrived: {car} (waiting={len(self.waiting_area)}/{self.max_waiting})\033[0m"
                )

    def _remove_car(self, cid):
        self.waiting_area = [c for c in self.waiting_area if c.id != cid]
        del self.car_patience[cid]
        self.removed_count += 1

    def _finish_repair(self, station):
        car, _, _ = self.repair_status[station]
        self.repair_status[station] = None
        self.success_count += 1
        if self.debug:
            print(
                f"[tick {self.current_time}] \033[92m<- Car {car.id} done at {station} (total serviced={self.success_count})\033[0m"
            )

    def can_accept(self, car, station):
        # 모든 스테이션에서 모든 차량 수용
        return True

    def get_repair_time(self, car, station):
        """
        A 정비소 : 소요 시간 20~25 틱 (랜덤)
        B 정비소 : 소요 시간 20~25 틱 (랜덤)
        C 정비소 : 소요 시간 20~25 틱 (랜덤)
        """
        return random.randint(20, 25)


if __name__ == "__main__":
    # 1) 환경 생성 및 시드 설정

    total_steps = 0

    for i in range(100):
        env = GarageEnv_1(debug=False, seed=i)

        # 2) 환경 리셋
        obs, _ = env.reset()
        total_reward = 0.0

        # 3) 테스트 루프
        max_steps = 100_000
        step = 0
        while True:
            # -----------------------------
            # Rule-based baseline policy:
            # 빈 정비소(station)가 있을 때, 대기열 맨 앞(car idx=0)의 차를 즉시 배치
            # 0 = no-op, 1=A, 2=B, 3=C (모두 idx=0)
            # 예약 가능한 station 순서: A, B, C
            action = 0
            if env.waiting_area:
                for station_idx, st in enumerate(["A", "B", "C"]):
                    if env.repair_status[st] is None:
                        # waiting_area[0] 차량을 st에 할당
                        action = (
                            station_idx + 1
                        )  # (action-1)//3 == 0, (action-1)%3 == station_idx
                        break
            # -----------------------------

            obs, reward, done, _, info = env.step(action)
            total_reward += reward

            if done:
                print("\n" + "\033[48;5;208m" + "\033[1m" + "\033[38;5;0m", end="")
                print("=== Simulation Finished ===")
                print(f" Steps taken : {step}")
                print(f" Total reward: {total_reward:.2f}")
                print(f" Serviced    : {info['serviced']}")
                print(f" Removed     : {info['removed']}")
                print("\033[0m")
                break

            step += 1
            if env.debug:
                time.sleep(SLEEP_TIME)
        else:
            print(f"\nStopped after {max_steps} steps (not done).")

        total_steps += step + (50 * info["removed"])  # 패널티 적용

    print(f"Avg steps : {total_steps / 100}")
