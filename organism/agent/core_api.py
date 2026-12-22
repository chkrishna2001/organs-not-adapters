"""What the agent loop needs of a core, on top of the vLLM frozen core. Weights are only read."""
from __future__ import annotations


class ChatCore:
    def __init__(self, core):
        self.core = core

    def _render(self, messages: list) -> str:
        return self.core.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                       **self.core.chat_template_kwargs)

    def chat(self, messages: list, max_new_tokens: int, temperature: float) -> str:
        out = self.core.llm.generate([self._render(messages)], self.core._sampling(temperature, max_new_tokens),
                                     use_tqdm=False)
        self.core.call_count = getattr(self.core, "call_count", 0) + 1
        return out[0].outputs[0].text.strip()

    def generate_many(self, prompts: list, temperature: float = 0.0, max_new_tokens: int = 256) -> list:
        return self.core.generate_many(prompts, temperature=temperature, max_new_tokens=max_new_tokens)

    def count_tokens(self, text: str) -> int:
        return len(self.core.tokenizer.encode(text))
