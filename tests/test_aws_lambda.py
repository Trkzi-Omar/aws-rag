import json

import pytest

from rag import aws_lambda


@pytest.fixture(autouse=True)
def local_pipeline(monkeypatch, pipeline):
    monkeypatch.setattr(aws_lambda, "_pipeline", lambda: pipeline)


def call(body: str, **event) -> tuple[int, dict]:
    response = aws_lambda.handler({"body": body, **event}, None)
    return response["statusCode"], json.loads(response["body"])


def test_answers_with_sources():
    status, payload = call('{"question": "Combien coûte un virement ?"}')

    assert status == 200
    assert payload["grounded"]
    assert payload["sources"][0]["title"] == "Virements > SEPA"


def test_refusal_is_not_grounded():
    status, payload = call('{"question": "Quelle heure est-il ?"}')

    assert status == 200
    assert not payload["grounded"]
    assert payload["sources"] == []


def test_logs_one_json_line_without_the_question(capsys):
    call('{"question": "Combien coûte un virement ?"}')

    log = json.loads(capsys.readouterr().out)
    assert log["event"] == "answer"
    assert log["refused"] == 0
    assert "virement" not in json.dumps(log)


def test_base64_body_from_api_gateway():
    status, _ = call("eyJxdWVzdGlvbiI6ICJ2aXJlbWVudCJ9", isBase64Encoded=True)

    assert status == 200


@pytest.mark.parametrize("body", ["", "not json", '{"q": "x"}', "[]"])
def test_bad_request(body):
    status, payload = call(body)

    assert status == 400
    assert "question" in payload["error"]
