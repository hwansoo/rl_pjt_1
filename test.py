from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from env.garage_1 import GarageEnv_1
from env.garage_2 import GarageEnv_2
from env.garage_3 import GarageEnv_3
import time
import argparse

def main():
    # 1) 모델 로드
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', required=True, type=int, default=1)
    parser.add_argument('--model', default="model/ppo.zip")
    args = parser.parse_args()

    model = PPO.load(args.model)
    total_steps = 0
    for i in range(100):

        # 1) 환경 생성

        if args.level == 1:
            env = DummyVecEnv([lambda: GarageEnv_1(debug=False)])
        elif args.level == 2:
            env = DummyVecEnv([lambda: GarageEnv_2(debug=False)])
        else:
            env = DummyVecEnv([lambda: GarageEnv_3(debug=False)])


        # 3) 환경 초기화
        obs = env.reset()
        total_reward = 0.
        step = 0
        while True:
            # 4) 에이전트 액션 예측 (deterministic=True로 테스트 시 안정적 행동)
            action, _ = model.predict(obs, deterministic=True)

            # 5) 한 스텝 진행
            obs, reward, terminated, info = env.step(action)

            total_reward += reward[0]
            step += 1
            # (선택) 중간 로그
            # if step % 1000 == 0:
            #     print(f"[Step {step}] reward={reward[0]:.1f}")

            # 6) 종료 체크
            if terminated:

                print("\n" + '\033[48;5;208m' + '\033[1m' + '\033[38;5;0m', end="")
                print(f"▶ Finished in {step} steps")
                print(f"Total reward: {total_reward:.2f},  Serviced: {info[0]['serviced']}, Removed: {info[0]['removed']}")
                print('\033[0m')

                break
            # time.sleep(0.01)
        total_steps += step + (50 * info[0]['removed'])

    print(f"Avg steps : {total_steps / 100}")

if __name__ == "__main__":
    main()