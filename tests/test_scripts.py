"""Tests for the pure helpers of the maintenance scripts."""

from scripts import create_readonly_role

_COLUMNS = {
    "employees": ["id", "name", "salary", "hired_date"],
    "transactions": ["id", "amount"],
}


def test_restricted_grants_exclude_sensitive_columns():
    statements = create_readonly_role.restricted_grant_statements(
        "restricted_ai", _COLUMNS, {"employees": ("salary",)}
    )
    assert statements[0].startswith("REVOKE ALL ON ALL TABLES")
    employees = next(s for s in statements if '"employees"' in s)
    assert '"salary"' not in employees
    assert '"name"' in employees
    assert any('"amount"' in s for s in statements)


def test_restricted_grants_are_column_level_only():
    statements = create_readonly_role.restricted_grant_statements(
        "restricted_ai", _COLUMNS, {"employees": ("salary",)}
    )
    for statement in statements[1:]:
        assert statement.startswith("GRANT SELECT (")


def test_table_with_only_sensitive_columns_gets_no_grant():
    statements = create_readonly_role.restricted_grant_statements(
        "restricted_ai", {"secrets": ["salary"]}, {"secrets": ("salary",)}
    )
    assert statements == [
        'REVOKE ALL ON ALL TABLES IN SCHEMA public FROM "restricted_ai";'
    ]
