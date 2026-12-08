"""Tests for the Text-to-SQL guardrails, number formatting and error text.

The guardrail tests list both harmless queries that must pass and attacks
that must stay blocked; the real protection is the read-only database role.
"""

import datetime
import decimal

import pytest

from app.services import analytics

# --- is_safe_select ---


def test_accepts_valid_select():
    assert analytics.is_safe_select("SELECT * FROM employees") is True


def test_accepts_select_with_join():
    sql = (
        "SELECT e.name, t.amount FROM employees e "
        "JOIN transactions t ON e.id = t.employee_id"
    )
    assert analytics.is_safe_select(sql) is True


def test_rejects_empty_string():
    assert analytics.is_safe_select("") is False


def test_rejects_whitespace_only():
    assert analytics.is_safe_select("   ") is False


def test_rejects_delete():
    assert analytics.is_safe_select("DELETE FROM employees") is False


def test_rejects_lowercase_delete():
    assert analytics.is_safe_select("delete from employees") is False


def test_rejects_drop():
    assert analytics.is_safe_select("DROP TABLE employees") is False


def test_rejects_update():
    assert analytics.is_safe_select("UPDATE employees SET salary = 0") is False


def test_rejects_insert():
    assert (
        analytics.is_safe_select("INSERT INTO employees VALUES (1, 'x')")
        is False
    )


def test_rejects_stacked_statements():
    assert (
        analytics.is_safe_select(
            "SELECT * FROM employees; DROP TABLE employees;"
        )
        is False
    )


def test_rejects_stacked_statements_case_insensitive():
    assert (
        analytics.is_safe_select(
            "select * from employees; drop table employees"
        )
        is False
    )


def test_rejects_non_select_start():
    assert analytics.is_safe_select("employees SELECT *") is False


# --- enforce_limit ---


def test_enforce_limit_adds_when_missing():
    result = analytics.enforce_limit("SELECT * FROM employees")
    assert "LIMIT 100" in result


def test_enforce_limit_preserves_existing():
    result = analytics.enforce_limit("SELECT * FROM employees LIMIT 5")
    assert result.count("LIMIT") == 1
    assert "LIMIT 5" in result


def test_enforce_limit_case_insensitive_detection():
    result = analytics.enforce_limit("SELECT * FROM employees limit 10")
    # Should not append a second LIMIT clause
    assert result.lower().count("limit") == 1


def test_enforce_limit_respects_custom_max_rows():
    result = analytics.enforce_limit("SELECT * FROM employees", max_rows=50)
    assert "LIMIT 50" in result


def test_enforce_limit_strips_trailing_semicolon():
    result = analytics.enforce_limit("SELECT * FROM employees;")
    assert result.endswith("LIMIT 100")
    assert ";" not in result


# --- format_value / _try_trivial_summary (number formatting) ---


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            decimal.Decimal("96400.000000000000"),
            "96,400.00",
        ),  # AVG() result: was printed verbatim
        (decimal.Decimal("11769.00"), "11,769.00"),  # NUMERIC money sum
        (decimal.Decimal("1500.5"), "1,500.50"),
        (decimal.Decimal(2024), "2024"),  # EXTRACT(YEAR ...): no separator
        (decimal.Decimal(125000), "125,000"),
        (5, "5"),
        (2024, "2024"),
        (125000, "125,000"),
        (-12345, "-12,345"),
        (3.14159, "3.14"),
        (0.0042, "0.0042"),  # tiny values are not rounded to 0.00
        (0.0, "0.00"),
        (True, "True"),
        (datetime.date(2024, 2, 14), "2024-02-14"),
        ("Engineering", "Engineering"),
    ],
)
def test_format_value(value, expected):
    assert analytics.format_value(value) == expected


def test_trivial_summary_formats_average():
    assert (
        analytics._try_trivial_summary(
            [{"average_salary": decimal.Decimal("96400.000000000000")}]
        )
        == "The average salary is 96,400.00."
    )


def test_trivial_summary_handles_null_result():
    # AVG()/SUM() over zero matching rows returns NULL, which used to be
    # printed as "is None."
    assert (
        analytics._try_trivial_summary([{"average_salary": None}])
        == "No matching data was found for that query."
    )


def test_trivial_summary_skips_multi_column_results():
    assert (
        analytics._try_trivial_summary([{"department": "HR", "count": 1}])
        is None
    )


# --- is_safe_select: harmless queries that used to be rejected ---


@pytest.mark.parametrize(
    "sql",
    [
        (
            "SELECT SUM(amount) FROM transactions "
            "WHERE category = 'Software Update'"
        ),
        "SELECT * FROM employees WHERE role = 'Delete Team Lead'",
        # A semicolon inside a string.
        "SELECT * FROM transactions WHERE category = 'Drop shipping; returns'",
        "SELECT * FROM employees WHERE name = 'O''Brien'",  # escaped quote
        "SELECT * FROM employees -- delete this comment later",
        "SELECT /* update: added hired_date */ name, hired_date FROM employees",
        (
            "WITH d AS (SELECT department, AVG(salary) AS a FROM employees "
            "GROUP BY department) "
            "SELECT * FROM d WHERE a > 90000"
        ),
        (
            "with recent as (select * from employees "
            "where hired_date > '2023-01-01') select count(*) from recent"
        ),
        "SELECT * FROM employees;",
        # Keywords as part of longer names.
        "SELECT created_at, updated_by FROM employees",
    ],
)
def test_accepts_harmless_queries(sql):
    assert analytics.is_safe_select(sql) is True


# --- is_safe_select: things that must stay blocked ---


@pytest.mark.parametrize(
    "sql",
    [
        # A data-modifying CTE.
        "WITH gone AS (DELETE FROM employees RETURNING *) SELECT * FROM gone",
        "WITH x AS (SELECT 1) UPDATE employees SET salary = 0",
        "SELECT * INTO employees_copy FROM employees",  # creates a table
        "SELECT 'harmless'; DROP TABLE employees",  # stacked after a string
        "SELECT 1 /* comment */ ; DELETE FROM employees",
        "SELECT * FROM employees WHERE name = 'unterminated",
        "SELECT E''' FROM employees",  # escape string
        "SELECT $$ ; DROP TABLE employees $$",  # dollar quoting
        "COPY employees TO '/tmp/x.csv'",
        "-- just a comment",
        "EXPLAIN ANALYZE DELETE FROM employees",
        "MERGE INTO employees USING x ON true WHEN MATCHED THEN DELETE",
    ],
)
def test_still_rejects_unsafe_queries(sql):
    assert analytics.is_safe_select(sql) is False


# --- enforce_limit ---


def test_enforce_limit_not_swallowed_by_trailing_comment():
    # Used to produce "SELECT * FROM transactions -- all rows LIMIT 100",
    # with the LIMIT commented out.
    result = analytics.enforce_limit("SELECT * FROM transactions -- all rows")
    assert "--" not in result
    assert result.rstrip().endswith("LIMIT 100")


def test_enforce_limit_caps_excessive_limit():
    assert analytics.enforce_limit(
        "SELECT * FROM transactions LIMIT 100000"
    ).endswith("LIMIT 100")


def test_enforce_limit_caps_limit_with_offset():
    assert analytics.enforce_limit(
        "SELECT * FROM transactions LIMIT 5000 OFFSET 10"
    ).endswith("LIMIT 100 OFFSET 10")


def test_enforce_limit_ignores_limit_inside_string():
    result = analytics.enforce_limit(
        "SELECT * FROM transactions WHERE category = 'LIMIT 5'"
    )
    assert result.endswith("LIMIT 100")
    assert "'LIMIT 5'" in result


def test_enforce_limit_keeps_double_dash_inside_string():
    result = analytics.enforce_limit(
        "SELECT * FROM employees WHERE name = 'a--b'"
    )
    assert "'a--b'" in result


# --- run_analytics_query: database errors are not shown to the user ---


@pytest.mark.asyncio
async def test_query_error_is_not_leaked(monkeypatch):
    async def fake_generate_sql(question):
        del question  # Unused.
        return "SELECT salary_bonus FROM employees"

    async def failing_execute(sql, timeout=5.0):
        raise RuntimeError('column "salary_bonus" does not exist')

    monkeypatch.setattr(analytics, "generate_sql", fake_generate_sql)
    monkeypatch.setattr(analytics, "execute_query", failing_execute)

    answer = await analytics.run_analytics_query("Show bonuses")
    assert "salary_bonus" not in answer
    assert "does not exist" not in answer
    assert "rephras" in answer
