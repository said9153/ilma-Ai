import pytest

from finetune.data.secrets import find_secrets


@pytest.mark.parametrize("text,kind", [
    ("key = 'AKIA" + "A" * 16 + "'", "aws_key"),
    ("token: ghp_" + "a" * 36, "github_token"),
    ("sk-" + "Ab3" * 12, "openai_key"),
    ("xoxb-1234567890-abcdef", "slack_token"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA" + "q" * 48, "private_key"),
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


B64 = "MIIEowIBAAKCAQEA" + "q" * 48


@pytest.mark.parametrize("text", [
    'SECRET_KEY = "k8s9d7f6g5h4j3k2l1qwertyzx"',
    'access_token = "a1B2c3D4e5F6g7H8i9J0kLmN"',
    'client_secret: "Zx9Yw8Vu7Ts6Rq5Po4Nm"',
    'db_password = "Sup3rS3cretPassw0rd!"',
    'AWS_SECRET_ACCESS_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"',
    "key = AIza" + "S" * 35,
    "stripe = sk_live_" + "a" * 24,
    "-----BEGIN ENCRYPTED PRIVATE KEY-----\n" + B64,
    "-----BEGIN RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,AB12\n\n" + B64,
])
def test_real_secret_forms_found(text):
    assert find_secrets(text) != []


@pytest.mark.parametrize("text", [
    "git clone git@github.com:foo/bar.git",
    'img.src = "icon@2x.png"',
    'if line.startswith("-----BEGIN RSA PRIVATE KEY-----"):',
])
def test_code_false_positives_kept(text):
    assert find_secrets(text) == []
