# Copied from gfm-rag gfmrag/graph_index_construction/langchain_util.py at commit b3e4321. Changes:
# - add ChatOllamaThink (ChatOllama + `think` flag; keeps message.thinking in response_metadata["thinking"])
# - init_langchain_model takes `think` and returns ChatOllamaThink for ollama
import json
import os
from typing import Any, Optional

from langchain_community.chat_models import ChatLlamaCpp, ChatOllama
from langchain_community.chat_models.ollama import (
    _chat_stream_response_to_chat_generation_chunk,
)
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_openai import ChatOpenAI
from langchain_together import ChatTogether


class ChatOllamaThink(ChatOllama):
    """ChatOllama that can send Ollama's top-level `think` flag (thinking models such as gemma4 think by default).

    The reasoning text (message.thinking) is kept in response_metadata["thinking"].
    """

    think: bool | None = None

    @property
    def _default_params(self) -> dict[str, Any]:
        params = super()._default_params
        if self.think is not None:
            params["think"] = self.think
        return params

    # shortcut: the async path (_achat_stream_with_aggregation) is not overridden, so ainvoke drops the thinking; upgrade if ainvoke is ever used.
    def _chat_stream_with_aggregation(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> ChatGenerationChunk:
        final_chunk: Optional[ChatGenerationChunk] = None
        thinking: list[str] = []
        for stream_resp in self._create_chat_stream(messages, stop, **kwargs):
            if stream_resp:
                chunk = _chat_stream_response_to_chat_generation_chunk(stream_resp)
                thinking.append(
                    json.loads(stream_resp).get("message", {}).get("thinking") or ""
                )
                if final_chunk is None:
                    final_chunk = chunk
                else:
                    final_chunk += chunk
                if run_manager:
                    run_manager.on_llm_new_token(
                        chunk.text,
                        chunk=chunk,
                        verbose=verbose,
                    )
        if final_chunk is None:
            raise ValueError("No data received from Ollama stream.")

        final_chunk.generation_info = {
            **(final_chunk.generation_info or {}),
            "thinking": "".join(thinking),
        }
        return final_chunk


def init_langchain_model(
    llm: str,
    model_name: str,
    temperature: float = 0.0,
    max_retries: int = 5,
    timeout: int = 60,
    n_ctx: int | None = None,
    low_vram: bool = False,
    think: bool | None = None,
    **kwargs: Any,
) -> ChatOpenAI | ChatTogether | ChatOllama | ChatLlamaCpp:
    """
    Initialize a language model from the langchain library.
    :param llm: The LLM to use, e.g., 'openai', 'together'
    :param model_name: The model name to use, e.g., 'gpt-3.5-turbo'
    :param think: ollama only: enable or disable thinking; None keeps the model's default
    """
    if llm == "openai":
        # https://python.langchain.com/v0.1/docs/integrations/chat/openai/

        assert model_name.startswith("gpt-")
        return ChatOpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            model=model_name,
            temperature=temperature,
            max_retries=max_retries,
            timeout=timeout,
            **kwargs,
        )
    elif llm == "nvidia":
        # https://python.langchain.com/docs/integrations/chat/nvidia_ai_endpoints/

        return ChatNVIDIA(
            nvidia_api_key=os.environ.get("NVIDIA_API_KEY"),
            base_url="https://integrate.api.nvidia.com/v1",
            model=model_name,
            temperature=temperature,
            **kwargs,
        )
    elif llm == "together":
        # https://python.langchain.com/v0.1/docs/integrations/chat/together/

        return ChatTogether(
            api_key=os.environ.get("TOGETHER_API_KEY"),
            model=model_name,
            temperature=temperature,
            **kwargs,
        )
    elif llm == "ollama":
        # https://python.langchain.com/v0.1/docs/integrations/chat/ollama/
        options = {}
        if n_ctx is not None:
            options["num_ctx"] = n_ctx

        return ChatOllamaThink(
            model=model_name,  # e.g., 'llama3'
            temperature=temperature,
            options=options if options else None,
            think=think,
            **kwargs,
        )

    elif llm == "llama.cpp":
        # https://python.langchain.com/v0.2/docs/integrations/chat/llamacpp/
        llama_kwargs = {
            "model_path": model_name,  # model_name is the model path (gguf file)
            "temperature": temperature,
            "verbose": True,
        }

        if n_ctx is not None:
            llama_kwargs["n_ctx"] = n_ctx

        if low_vram:
            llama_kwargs["low_vram"] = True

        llama_kwargs.update(kwargs)

        return ChatLlamaCpp(**llama_kwargs)

    else:
        # add any LLMs you want to use here using LangChain
        raise NotImplementedError(f"LLM '{llm}' not implemented yet.")
