from typing import List, Optional
from src.chunking import DocumentChunk

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_SYSTEM_PROMPT = (
    "You are an expert technical assistant. "
    "Answer the user's question directly and concisely using ONLY "
    "the provided context. If the answer cannot be found in the context, "
    "say 'I cannot answer based on the provided context.' "
    "Do not invent or hallucinate information."
)


class PromptBuilder:
    """
    Constructs structured prompts for the LLM within a bounded context budget.
    Owns the single grounding system prompt to prevent hallucinations.
    """

    def __init__(
        self,
        max_chunks: int = 5,
        max_context_chars: int = 8000,
    ) -> None:
        """Initialize the prompt builder with context budget limits."""
        self.system_prompt = DEFAULT_SYSTEM_PROMPT
        self.max_chunks = max_chunks
        self.max_context_chars = max_context_chars

    def build_prompt(
        self,
        question: str,
        retrieved_chunks: List[DocumentChunk],
    ) -> str:
        """
        Assembles the bounded top-k chunks and the user's question
        into a single user-role prompt string.
        """
        context_parts: List[str] = []
        used_chars = 0

        for i, chunk in enumerate(retrieved_chunks[:self.max_chunks]):
            entry = (
                f"--- SOURCE {i + 1}: {chunk.file_path} ---\n"
                f"{chunk.content}\n"
            )
            if context_parts and used_chars + len(entry) > (
                self.max_context_chars
            ):
                break
            if len(entry) > self.max_context_chars:
                entry = entry[:self.max_context_chars]
            context_parts.append(entry)
            used_chars += len(entry)

        full_context = "\n".join(context_parts)

        return (
            f"=== CONTEXT ===\n"
            f"{full_context}\n"
            f"=== END CONTEXT ===\n\n"
            f"Question: {question}\n"
            f"Answer:"
        )


class LLMEngine:
    """
    Handles the loading and CPU inference of the Qwen3-0.6B model.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B") -> None:
        """Load the tokenizer and causal LM weights onto CPU."""
        self.model_name = model_name

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float32,
            trust_remote_code=True,
        )
        print("Model loaded successfully.")

        self.model.to("cpu")  # type: ignore[arg-type]
        self.model.eval()  # type: ignore[no-untyped-call]

    def generate_answer(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        system_prompt: Optional[str] = None,
        enable_thinking: bool = False,
    ) -> str:
        """
        Tokenizes the prompt using the model's chat template, runs CPU
        generation, strips Qwen3 reasoning tags, and returns the final answer.
        """
        messages = [
            {
                "role": "system",
                "content": system_prompt or DEFAULT_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        try:
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        if not isinstance(formatted_prompt, str):
            raise TypeError("Formatted prompt must be a string.")

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
        ).to("cpu")

        prompt_length = inputs.input_ids.shape[1]

        terminators: List[int] = []
        if isinstance(self.tokenizer.eos_token_id, int):
            terminators.append(self.tokenizer.eos_token_id)

        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if (
            isinstance(im_end_id, int)
            and im_end_id != self.tokenizer.unk_token_id
            and im_end_id not in terminators
        ):
            terminators.append(im_end_id)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                do_sample=True,
                eos_token_id=terminators or self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_tokens = outputs[0][prompt_length:]
        answer = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        )

        if not isinstance(answer, str):
            raise TypeError("Decoded answer must be a string.")

        if "</think>" in answer:
            answer = answer.split("</think>")[-1]
        elif "<think>" in answer:
            answer = answer.split("<think>")[0]

        cleaned = answer.strip()
        if not cleaned:
            return "I cannot answer based on the provided context."
        return cleaned
