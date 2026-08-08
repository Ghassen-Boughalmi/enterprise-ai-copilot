from app.services.analytics import is_safe_select, enforce_limit


# --- is_safe_select ---

def test_accepts_valid_select():
    assert is_safe_select("SELECT * FROM employees") is True


def test_accepts_select_with_join():
    sql = "SELECT e.name, t.amount FROM employees e JOIN transactions t ON e.id = t.employee_id"
    assert is_safe_select(sql) is True


def test_rejects_empty_string():
    assert is_safe_select("") is False


def test_rejects_whitespace_only():
    assert is_safe_select("   ") is False


def test_rejects_delete():
    assert is_safe_select("DELETE FROM employees") is False


def test_rejects_lowercase_delete():
    assert is_safe_select("delete from employees") is False


def test_rejects_drop():
    assert is_safe_select("DROP TABLE employees") is False


def test_rejects_update():
    assert is_safe_select("UPDATE employees SET salary = 0") is False


def test_rejects_insert():
    assert is_safe_select("INSERT INTO employees VALUES (1, 'x')") is False


def test_rejects_stacked_statements():
    assert is_safe_select("SELECT * FROM employees; DROP TABLE employees;") is False


def test_rejects_stacked_statements_case_insensitive():
    assert is_safe_select("select * from employees; drop table employees") is False


def test_rejects_non_select_start():
    assert is_safe_select("employees SELECT *") is False


# --- enforce_limit ---

def test_enforce_limit_adds_when_missing():
    result = enforce_limit("SELECT * FROM employees")
    assert "LIMIT 100" in result


def test_enforce_limit_preserves_existing():
    result = enforce_limit("SELECT * FROM employees LIMIT 5")
    assert result.count("LIMIT") == 1
    assert "LIMIT 5" in result


def test_enforce_limit_case_insensitive_detection():
    result = enforce_limit("SELECT * FROM employees limit 10")
    # Should not append a second LIMIT clause
    assert result.lower().count("limit") == 1


def test_enforce_limit_respects_custom_max_rows():
    result = enforce_limit("SELECT * FROM employees", max_rows=50)
    assert "LIMIT 50" in result


def test_enforce_limit_strips_trailing_semicolon():
    result = enforce_limit("SELECT * FROM employees;")
    assert result.endswith("LIMIT 100")
    assert ";" not in result