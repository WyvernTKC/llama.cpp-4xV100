import pytest
from utils import *
from test_systemone import TEST_QUESTIONS, TEST_STATE

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_ctx = 4096
    server.server_metrics = True


def ask(questions: dict, state=TEST_STATE):
    return server.make_request("POST", "/decision", data={"state": state, "questions": questions})


def probabilities(answer: dict) -> list[float]:
    return [answer["noul"]] if answer["type"] == "noul" else list(answer["probabilities"].values())


@pytest.mark.parametrize("n_slots", [1, 2, 4])
def test_decision_chat_model(n_slots: int):
    global server
    server.n_slots = n_slots
    server.n_ctx = 4096 * n_slots
    server.start()
    res = ask(TEST_QUESTIONS)
    assert res.status_code == 200
    assert res.body["usage"]["output_tokens"] == 0
    answers = res.body["answers"]
    assert list(answers.keys()) == list(TEST_QUESTIONS.keys())
    for answer in answers.values():
        assert 0.0 < answer["coverage"] <= 1.0 + 1e-4
        assert all(0.0 <= p <= 1.0 for p in probabilities(answer))
    assert abs(sum(probabilities(answers["route"])) - 1.0) < 1e-4
    assert abs(sum(probabilities(answers["urgency"])) - 1.0) < 1e-4

    # a question does not depend on the other questions of the request
    for key, question in TEST_QUESTIONS.items():
        res = ask({key: question})
        assert res.status_code == 200
        assert probabilities(res.body["answers"][key]) == pytest.approx(probabilities(answers[key]), abs=1e-3)


def test_decision_state_is_read_once():
    global server
    server.n_slots = 1
    server.start()
    state = "The quick brown fox jumps over the lazy dog. " * 20
    n_first = ask({"a": TEST_QUESTIONS["angry"]}, state).body["usage"]["input_tokens"]
    before = server.make_request("GET", "/metrics").body
    ask({"r": TEST_QUESTIONS["route"], "u": TEST_QUESTIONS["urgency"]}, state)
    after = server.make_request("GET", "/metrics").body

    def n_processed(text: str) -> int:
        return int(float(next(line for line in text.splitlines() if line.startswith("llamacpp:prompt_tokens_total")).split(" ")[1]))
    assert n_processed(after) - n_processed(before) < n_first


@pytest.mark.parametrize("data", [
    {"questions": TEST_QUESTIONS},
    {"state": TEST_STATE},
    {"state": TEST_STATE, "questions": {"q": {"type": "choice", "instructions": "?", "criteria": {}}}},
    {"state": TEST_STATE, "questions": {"q": {"type": "box", "instructions": "?"}}},
])
def test_decision_invalid_request(data: dict):
    global server
    server.start()
    res = server.make_request("POST", "/decision", data=data)
    assert res.status_code == 400


def test_systemone_needs_decision_model():
    global server
    server.start()
    res = server.make_request("POST", "/v1/systemone", data={"state": TEST_STATE, "questions": TEST_QUESTIONS})
    assert res.status_code == 501
