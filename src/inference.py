# src/inference.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class EcommerceLLMInference:
    def __init__(self, model_path: str = "fine-tuned-llm"):
        """
        Initialize the inference pipeline.
        Args:
            model_path (str): Path to the fine-tuned model directory or Hugging Face hub id.
        """
        print(f"Loading model from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """
        Generate text from a given prompt.
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run inference with fine-tuned LLM")
    parser.add_argument("--model_path", type=str, default="fine-tuned-llm", help="Path to fine-tuned model")
    parser.add_argument("--prompt", type=str, required=True, help="Prompt for generation")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)

    args = parser.parse_args()

    generator = EcommerceLLMInference(model_path=args.model_path)
    output = generator.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print("\n=== Generated Output ===")
    print(output)
