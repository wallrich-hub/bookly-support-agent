import pytest

from app.backend import data


@pytest.fixture(autouse=True)
def clean_verification_state():
    """Codes and send counters are per process; one test's sign-ins must not
    throttle the next test's."""
    data.VERIFICATION_CODES.clear(); data.VERIFICATION_SENDS.clear(); data.OUTBOX.clear()
    yield
    data.VERIFICATION_CODES.clear(); data.VERIFICATION_SENDS.clear(); data.OUTBOX.clear()
