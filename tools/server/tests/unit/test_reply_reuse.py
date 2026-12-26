import base64
import struct
import zlib
import pytest
from utils import *

# the tokens that a model samples are not always the ones that the tokenizer picks for the same text
# a reply that the client sends back must still match the cached state

server = ServerPreset.tinygemma3()

N_REPLY = 32


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinygemma3()
    server.n_slots = 1
    server.n_ctx = 2048
    server.temperature = 0.0
    server.jinja = True


def make_png(rgb, size: int = 32) -> str:
    def chunk(name: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    rows = (b"\x00" + bytes(rgb) * size) * size
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def tokenize(text: str) -> list:
    res = server.make_request("POST", "/tokenize", data={"content": text})
    assert res.status_code == 200
    return res.body["tokens"]


def chat(messages: list, **kwargs):
    res = server.make_request("POST", "/v1/chat/completions", data={"messages": messages, **kwargs})
    assert res.status_code == 200, res.body
    return res.body


# the reply is N_REPLY times the letter, one token each: the tokenizer would join them
def chat_split_reply(messages: list, letter: str = "a"):
    token = tokenize(letter)
    assert len(token) == 1
    assert len(tokenize(letter * N_REPLY)) < N_REPLY

    body = chat(messages, max_tokens=2 * N_REPLY, logit_bias=[[token[0], 100]], grammar=f'root ::= "{letter * N_REPLY}"')
    choice = body["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == letter * N_REPLY
    assert body["usage"]["completion_tokens"] == N_REPLY + 1  # with the end of turn token
    return choice["message"], n_prompt(body) + N_REPLY


def n_prompt(body) -> int:
    return body["timings"]["cache_n"] + body["timings"]["prompt_n"]


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def test_reply_with_other_tokens():
    global server
    server.start()
    messages = [user("Hello")]

    # the second reply comes after a prompt that already uses the tokens of the first one
    for text in ["And then?", "Go on"]:
        reply, n_cached = chat_split_reply(messages)
        messages += [reply, user(text)]
        body = chat(messages, max_tokens=1)
        assert body["timings"]["cache_n"] == n_cached

    # the same text without the cache: the tokens of the tokenizer
    body = chat(messages, max_tokens=1, cache_prompt=False)
    assert body["timings"]["cache_n"] == 0
    assert body["timings"]["prompt_n"] < n_cached


def test_reply_edited():
    global server
    server.debug = True  # to get the "__verbose" object in the response
    server.start()
    messages = [user("Hello")]
    reply, n_cached = chat_split_reply(messages)

    # the edit is after the first half of the reply, it must not be replaced by the cached text
    text = reply["content"][:N_REPLY // 2] + " b"
    edited = messages + [{"role": "assistant", "content": text}, user("And then?")]
    body = chat(edited, max_tokens=1)
    assert body["timings"]["cache_n"] < n_cached
    assert text in body["__verbose"]["prompt"]


def test_reply_with_image():
    global server
    server.start()
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "What is this"},
        {"type": "image_url", "image_url": {"url": make_png((200, 30, 30))}},
    ]}]
    reply, n_cached = chat_split_reply(messages)

    # the image after the reply moves with the tokens before it
    messages += [reply, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": make_png((30, 30, 200))}},
        {"type": "text", "text": "And this"},
    ]}]
    reply, n_cached_2 = chat_split_reply(messages, "b")
    assert n_cached_2 > n_cached

    messages += [reply, user("And then?")]
    body = chat(messages, max_tokens=1)
    assert body["timings"]["cache_n"] == n_cached_2


def test_reply_from_prompt_cache():
    global server
    server.cache_ram = 100
    server.start()
    messages = [user("Hello")]
    reply, n_cached = chat_split_reply(messages)

    # another chat takes the slot
    chat_split_reply([user("Something else that is not in the first chat, long enough to replace it")], "b")

    body = chat(messages + [reply, user("And then?")], max_tokens=1)
    assert body["timings"]["cache_n"] == n_cached


@pytest.mark.parametrize("n_slots", [2, 4])
def test_reply_with_several_slots(n_slots: int):
    global server
    server.n_slots = n_slots
    server.start()
    chats = [[user(f"Hello {i}, {'x ' * (i + 1)}")] for i in range(n_slots)]
    letters = "abcd"

    n_cached = []
    for i, messages in enumerate(chats):
        reply, n = chat_split_reply(messages, letters[i])
        messages += [reply, user("And then?")]
        n_cached.append(n)

    for i, messages in enumerate(chats):
        body = chat(messages, max_tokens=1)
        assert body["timings"]["cache_n"] == n_cached[i]


def test_special_tokens_in_text():
    global server
    server.chat_input_special = False
    server.start()
    messages = [user("Hello")]
    reply, n_cached = chat_split_reply(messages)
    chat(messages + [reply, user("And then?")], max_tokens=1)

    # the text looks like the cached prompt, but its control tokens are only text here, so the match ends with the reply
    text = reply["content"] + "<end_of_turn>\n<start_of_turn>user\nAnd then?"
    fake = messages + [{"role": "assistant", "content": text}]
    body = chat(fake, max_tokens=1)
    assert body["timings"]["cache_n"] == n_cached
    # the rest has the same tokens as without the cache
    n_cache_off = n_prompt(chat(fake, max_tokens=1, cache_prompt=False))
    assert n_prompt(body) == n_cache_off + N_REPLY - len(tokenize(reply["content"]))
