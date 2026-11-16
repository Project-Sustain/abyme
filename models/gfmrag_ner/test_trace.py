# Offline check: LLMNERModel forwards client kwargs to ChatOllama (no network call at construction).
from .llm_ner_model import LLMNERModel

m = LLMNERModel(llm_api="ollama", model_name="gemma4:12b", think=False, num_predict=7, base_url="http://localhost:9999")
assert m.client.num_predict == 7 and m.client.base_url == "http://localhost:9999"
assert m.client.think is False
print("ok")
