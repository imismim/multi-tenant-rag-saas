import base64
import json
import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from app.core.security import AccessTokenCodec, PasswordHasher
from app.domain.errors import AuthenticationError

SECRET = "test-secret-" + "x" * 32
TTL = timedelta(minutes=30)


@pytest.fixture(scope="module")
def hasher() -> PasswordHasher:
    return PasswordHasher()


@pytest.fixture
def codec() -> AccessTokenCodec:
    return AccessTokenCodec(secret=SECRET, algorithm="HS256", ttl=TTL)


# --- Password hashing ---


def test_hash_uses_argon2id(hasher: PasswordHasher) -> None:
    assert hasher.hash("correct horse battery").startswith("$argon2id$")


def test_hash_is_salted(hasher: PasswordHasher) -> None:
    assert hasher.hash("same password") != hasher.hash("same password")


def test_verify_accepts_the_right_password(hasher: PasswordHasher) -> None:
    password_hash = hasher.hash("correct horse battery")

    assert hasher.verify(password_hash, "correct horse battery") is True


def test_verify_rejects_a_wrong_password(hasher: PasswordHasher) -> None:
    password_hash = hasher.hash("correct horse battery")

    assert hasher.verify(password_hash, "wrong horse battery") is False


def test_verify_rejects_a_malformed_hash(hasher: PasswordHasher) -> None:
    assert hasher.verify("not-an-argon2-hash", "anything") is False


def test_verify_dummy_never_matches(hasher: PasswordHasher) -> None:
    assert hasher.verify_dummy("any password at all") is False


# --- Access tokens ---


def _decode_unverified(token: str) -> dict[str, object]:
    return jwt.decode(token, options={"verify_signature": False})


def test_access_token_round_trip(codec: AccessTokenCodec) -> None:
    user_id = uuid.uuid4()

    assert codec.verify(codec.issue(user_id)) == user_id


def test_access_token_claims(codec: AccessTokenCodec) -> None:
    user_id = uuid.uuid4()
    now = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)

    claims = _decode_unverified(codec.issue(user_id, now=now))

    assert claims == {
        "sub": str(user_id),
        "iat": int(now.timestamp()),
        "exp": int((now + TTL).timestamp()),
        "type": "access",
    }


def test_expired_access_token_is_rejected(codec: AccessTokenCodec) -> None:
    issued_long_ago = datetime.now(UTC) - TTL - timedelta(seconds=1)
    token = codec.issue(uuid.uuid4(), now=issued_long_ago)

    with pytest.raises(AuthenticationError) as exc_info:
        codec.verify(token)
    assert exc_info.value.code == "invalid_token"


def test_access_token_signed_with_another_secret_is_rejected(codec: AccessTokenCodec) -> None:
    other = AccessTokenCodec(secret="other-secret-" + "y" * 32, algorithm="HS256", ttl=TTL)

    with pytest.raises(AuthenticationError) as exc_info:
        codec.verify(other.issue(uuid.uuid4()))
    assert exc_info.value.code == "invalid_token"


def _sign(claims: dict[str, object], secret: str = SECRET) -> str:
    return jwt.encode(claims, secret, algorithm="HS256")


def _valid_claims() -> dict[str, object]:
    now = datetime.now(UTC)
    return {
        "sub": str(uuid.uuid4()),
        "iat": int(now.timestamp()),
        "exp": int((now + TTL).timestamp()),
        "type": "access",
    }


@pytest.mark.parametrize(
    "token",
    [
        pytest.param(_sign({**_valid_claims(), "type": "refresh"}), id="wrong-type"),
        pytest.param(_sign({**_valid_claims(), "sub": "not-a-uuid"}), id="sub-not-uuid"),
        pytest.param(
            _sign({k: v for k, v in _valid_claims().items() if k != "exp"}), id="missing-exp"
        ),
        pytest.param(
            _sign({k: v for k, v in _valid_claims().items() if k != "type"}), id="missing-type"
        ),
        pytest.param(jwt.encode(_valid_claims(), key=None, algorithm="none"), id="alg-none"),
        pytest.param("not.a.jwt", id="garbage"),
    ],
)
def test_invalid_access_tokens_are_rejected(codec: AccessTokenCodec, token: str) -> None:
    with pytest.raises(AuthenticationError) as exc_info:
        codec.verify(token)
    assert exc_info.value.code == "invalid_token"


def test_tampered_access_token_is_rejected(codec: AccessTokenCodec) -> None:
    header, _payload, signature = codec.issue(uuid.uuid4()).split(".")
    forged_payload = base64.urlsafe_b64encode(json.dumps(_valid_claims()).encode()).decode()
    forged_payload = forged_payload.rstrip("=")

    with pytest.raises(AuthenticationError):
        codec.verify(f"{header}.{forged_payload}.{signature}")
