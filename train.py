
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.monitor import Monitor
from env.garage_1 import GarageEnv_1
from env.garage_2 import GarageEnv_2
from env.garage_3 import GarageEnv_3
import json
import argparse

def load_config(path="./config/ppo_config.json"):
    with open(path, "r") as f:
        return json.load(f)

def make_env(debug=False, level=1, seed=None):
    def _init():
        if level == 1:
            env = GarageEnv_1(debug=debug, seed=None)
        elif level == 2:
            env = GarageEnv_2(debug=debug, seed=None)
        else:
            env = GarageEnv_3(debug=debug, seed=None)
        env = Monitor(env)
        return env
    return _init

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', required=True, type=int, default=1)
    args = parser.parse_args()

    cfg = load_config()

    # 1) Monitor 래핑 → DummyVecEnv → VecMonitor (vectorized 환경에서도 모니터 유지)
    env = DummyVecEnv([make_env(debug=False, level=args.level,seed=cfg.get("seed"))])
    env = VecMonitor(env)

    # 2) PPO 생성 (tensorboard_log 지정)
    model = PPO(
        "MlpPolicy",
        env,
        tensorboard_log= cfg["tensorboard_log"],
        learning_rate=   cfg["learning_rate"],
        n_steps=         cfg["n_steps"],
        batch_size=      cfg["batch_size"],
        n_epochs=        cfg["n_epochs"],
        gamma=           cfg["gamma"],
        gae_lambda=      cfg["gae_lambda"],
        clip_range=      cfg["clip_range"],
        ent_coef=        cfg["ent_coef"],
        verbose=         cfg["verbose"]
    )

    # 3) 학습
    model.learn(total_timesteps=cfg["total_timesteps"])

    # 4) 저장
    model.save(cfg["save_path"])
    print(f"Saved: {cfg['save_path']}.zip")

if __name__ == "__main__":
    main()