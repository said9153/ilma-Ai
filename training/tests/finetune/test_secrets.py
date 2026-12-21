import pytest

from finetune.data.secrets import find_secrets


@pytest.mark.parametrize("text,kind", [
    ("key = 'AKIA" + "A" * 16 + "'", "aws_key"),
    ("token: ghp_" + "a" * 36, "github_token"),
    ("sk-" + "Ab3" * 12, "openai_key"),
    ("xoxb-1234567890-abcdef", "slack_token"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIE", "private_key"),
    ('password = "hunter2hunter2"', "assigned_secret"),
    ("mail me at rahim.k@gmail.com", "email"),
])
def test_secret_found(text, kind):
    assert kind in find_secrets(text)


@pytest.mark.parametrize("text", [
    'password = os.getenv("DB_PASS")',
    'api_key = "<YOUR_KEY>"',
    'token = "xxxxxxxxxxxxxxxx"',
    'api_key = "your-api-key-here"',
    'secret = "${SECRET_VALUE}"',
    "contact: user@example.com",
    "send to noreply@company.com",
    "def sk(x): return x",
    "পাসওয়ার্ড কখনো কোডে লিখবেন না।",
])
def test_clean_text_kept(text):
    assert find_secrets(text) == []
