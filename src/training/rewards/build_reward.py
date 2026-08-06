from src.training.rewards.R2 import RewardR2
from src.training.rewards.R3 import RewardR3
from src.training.utils.config import CONFIG

def build_reward(reward_type):
    
    if reward_type == "R2":
        return RewardR2(CONFIG["R2_lambda"], CONFIG["max_completion_length"])
    if reward_type == "R3":
        r3 = RewardR3(
            CONFIG["R3_calibration_factor"], CONFIG["R3_warmup_steps"],
            CONFIG["R3_partial_reward"], CONFIG["R3_history_size"])
        return r3
    
    raise ValueError(f"Unknown reward_type: {reward_type}")