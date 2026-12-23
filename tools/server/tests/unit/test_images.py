import pytest
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()


@pytest.mark.parametrize("path", ["/v1/images/generations", "/images/generations", "/v1/images/edits", "/images/edits"])
def test_images_without_image_model(path: str):
    global server
    server.start()
    res = server.make_request("POST", path, data={"prompt": "a cat"})
    assert res.status_code == 501
    assert res.body["error"]["type"] == "not_supported_error"


def test_images_with_a_wrong_image_model(monkeypatch):
    global server
    server.start()
    path = server.make_request("GET", "/props").body["model_path"]
    server.stop()
    # a file without the parts of an image model must not start
    monkeypatch.setenv("LLAMA_ARG_IMAGE_MODEL", path)
    with pytest.raises(RuntimeError, match="died"):
        server.start(timeout_seconds=20)


def test_mcp_images_without_image_model(monkeypatch):
    global server
    monkeypatch.setenv("LLAMA_ARG_MCP_IMAGES", "1")
    with pytest.raises(RuntimeError, match="died"):
        server.start(timeout_seconds=20)
