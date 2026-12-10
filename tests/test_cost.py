from decimal import Decimal

from app.config import Settings
from app.logging_store import estimate_cost_usd

PRICES = Settings(
    chat_input_usd_per_1m=0.40, chat_output_usd_per_1m=1.60, embedding_usd_per_1m=0.02
)


def test_one_million_tokens_of_each_kind_costs_the_list_price():
    assert estimate_cost_usd(PRICES, 1_000_000, 0, 0) == Decimal("0.020000")
    assert estimate_cost_usd(PRICES, 0, 1_000_000, 0) == Decimal("0.400000")
    assert estimate_cost_usd(PRICES, 0, 0, 1_000_000) == Decimal("1.600000")


def test_typical_answer_cost():
    # A real /ask from Wednesday: 9 embedding tokens, 836 in, 33 out.
    # 9*0.02 + 836*0.40 + 33*1.60 = 0.18 + 334.4 + 52.8 = 387.38 per million
    assert estimate_cost_usd(PRICES, 9, 836, 33) == Decimal("0.000387")


def test_threshold_refusal_costs_only_the_question_embedding():
    assert estimate_cost_usd(PRICES, 12, 0, 0) == Decimal("0.000000")  # 0.00000024, rounds down


def test_zero_tokens_cost_nothing():
    assert estimate_cost_usd(PRICES, 0, 0, 0) == Decimal(0)


def test_rounds_half_up_to_six_places():
    # 0.0000005 exactly: half a micro-dollar rounds up, not to the nearest even digit.
    assert estimate_cost_usd(PRICES, 25, 0, 0) == Decimal("0.000001")


def test_prices_come_from_settings():
    doubled = Settings(chat_input_usd_per_1m=0.80, chat_output_usd_per_1m=3.20)
    assert estimate_cost_usd(doubled, 0, 1_000_000, 1_000_000) == Decimal("4.000000")
