"""A local model must never be able to write without end (ai_workflow/model_loader.py). Offline."""
from ai_workflow import model_loader as ml


class FakeClient:
    def chat(self, **kwargs):
        self.options = kwargs["options"]
        return {"message": {"role": "assistant", "content": "cut off ..."}}


def test_every_local_call_has_an_answer_limit():
    client = FakeClient()
    model = ml.LoadedModel(key="k", tag="t", mode="gpu", client=client)
    reply = model.chat_message([], tools=[], options={"temperature": 0})
    assert client.options["num_predict"] == ml.MAX_TOOL_CALL_TOKENS and client.options["temperature"] == 0
    assert client.options["num_ctx"] and reply["tool_calls"] == []
    model.chat([], format="json", options={"temperature": 0})
    assert client.options["num_predict"] == ml.MAX_ANSWER_TOKENS
    model.chat([], options={"num_predict": 5})                       # a caller can still choose its own limit
    assert client.options["num_predict"] == 5
