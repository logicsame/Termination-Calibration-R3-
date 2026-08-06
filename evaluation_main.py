from pathlib import Path
from datetime import datetime
from evaluation.utils.ablation import run_token_ablation
from src.evaluation.dataset.dataset import load_gsm8k, load_math_test, load_gpqa, load_arc_challenge, load_aime
import os 
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

# Pick 3-4 models to test
TEST_MODELS = [

    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    "Md-Hakim/decs_r3-final"
    "Md-Hakim/Deepseek_R1_training_1.5b_450"
    "Md-Hakim/paper2-7b-r1_answer_only-step450"
   
]

# Token limits to test
TOKEN_LIMITS = [300,500,1000,2000,4000]

# Test on these datasets
TEST_DATASETS = {
    'gsm8k': (load_gsm8k, 'math'),
    'math_test': (load_math_test, 'math'),
    # 'gpqa': (load_gpqa, 'multiple_choice'), 
    'arc_challenge': (load_arc_challenge, 'multiple_choice')
    # 'aime': (load_aime, 'math')
}

SAMPLES_PER_DATASET = 300

OUTPUT_DIR = Path("token_ablation_results")
OUTPUT_DIR.mkdir(exist_ok=True)

def main(start_id: int = 0, end_id: int = None):
    from huggingface_hub import login
    login(token=os.environ.get("HF_TOKEN", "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"))
    run_token_ablation(start_id=start_id, end_id=end_id)

if __name__ == "__main__":
    START_ID = 0
    END_ID   = 300

    main(start_id=START_ID, end_id=END_ID)