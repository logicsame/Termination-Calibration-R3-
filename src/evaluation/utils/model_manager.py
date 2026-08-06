import torch


class ModelManager:
    """vLLM-backed model manager."""

    def __init__(self, model_name: str, device: str = "cuda", debug: bool = False):
        from vllm import LLM
        from transformers import AutoTokenizer

        self.model_name = model_name
        self.debug = debug

        print(f"🔧 Loading model via vLLM: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.llm = LLM(
            model=model_name,
            dtype="float16",
            gpu_memory_utilization=0.90,
            max_model_len=4608,
            enforce_eager=True,
            download_dir="/persistent-storage/hf_cache",
            trust_remote_code=True,
        )
        print(f"✅ Model loaded via vLLM: {model_name}")

    def detect_repetition(self, text: str, threshold: int = 3) -> bool:
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if len(sentences) < threshold:
            return False
        if len(set(sentences[-threshold:])) == 1:
            return True
        for phrase in ['The question asked', 'The answer is', 'Therefore']:
            if text.count(phrase) > 3:
                return True
        return False

    def generate(self, prompt: str, max_new_tokens: int = 300):
        from vllm import SamplingParams
        import time

        sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_new_tokens,
        )

        start = time.time()
        outputs = self.llm.generate([prompt], sampling_params, use_tqdm=False)
        gen_time = time.time() - start

        out = outputs[0]
        generated = out.outputs[0].text
        full_text = prompt + generated
        input_tokens = len(out.prompt_token_ids)
        output_tokens = len(out.outputs[0].token_ids)

        if self.debug and self.detect_repetition(generated):
            print(f"⚠️ REPETITION DETECTED")

        return full_text, gen_time, input_tokens, output_tokens

    def cleanup(self):
        del self.llm
        torch.cuda.empty_cache()
        print(f"🗑️ Cleaned up {self.model_name}")

