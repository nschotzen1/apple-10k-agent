import pytest

from tools.calculator import Calculator


@pytest.fixture
def calculator() -> Calculator:
    return Calculator()


def test_rd_share_of_revenue_from_ground_truth(calculator):
    result = calculator.run({"expression": "45765 / 478834 * 100"})

    assert not result.is_error
    assert result.content == "45765 / 478834 * 100 = 9.557592"


def test_whole_number_result_has_no_decimal_point(calculator):
    assert calculator.run({"expression": "(2 + 3) * 4"}).content == "(2 + 3) * 4 = 20"


def test_negative_numbers_and_powers(calculator):
    # Growth rates need powers: (end / start) ** (1 / years) - 1
    assert calculator.run({"expression": "-2 ** 2"}).content == "-2 ** 2 = -4"


def test_division_by_zero_is_an_error_result_not_a_crash(calculator):
    result = calculator.run({"expression": "1 / 0"})

    assert result.is_error
    assert "division by zero" in result.content


@pytest.mark.parametrize("expression", ["__import__('os')", "x + 1", "abs(-1)", "[1, 2]"])
def test_anything_but_arithmetic_is_refused(calculator, expression):
    result = calculator.run({"expression": expression})

    assert result.is_error
    assert "only numbers" in result.content


def test_thousands_separators_get_a_helpful_error(calculator):
    # "45,765" is a tuple in Python; tell the model how to fix it.
    result = calculator.run({"expression": "45,765 / 478,834"})

    assert result.is_error
    assert "without commas" in result.content


def test_huge_powers_are_refused(calculator):
    result = calculator.run({"expression": "10 ** 100000"})

    assert result.is_error
    assert "exponent" in result.content


def test_unparseable_expression_is_an_error_result(calculator):
    assert calculator.run({"expression": "2 +"}).is_error


def test_tool_reads_its_description_from_the_prompts_folder(calculator):
    assert calculator.name == "calculator"
    assert "arithmetic" in calculator.description
    assert calculator.input_schema["required"] == ["expression"]


@pytest.mark.parametrize("expression", ["1e308 * 10", "(-8) ** 0.5"])
def test_results_that_are_not_a_real_finite_number_are_errors(calculator, expression):
    result = calculator.run({"expression": expression})

    assert result.is_error
    assert "not a finite real number" in result.content
