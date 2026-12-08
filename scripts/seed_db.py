#!/usr/bin/env python3
"""Recreates the demo `employees` and `transactions` tables with sample rows.

Destructive: drops both tables first. Run from the project root:

  python -m scripts.seed_db
"""

import asyncio
import datetime

import asyncpg

from app.core import db

_CREATE_EMPLOYEES = """
    CREATE TABLE employees (
        id SERIAL PRIMARY KEY,
        name VARCHAR(100) NOT NULL,
        role VARCHAR(100) NOT NULL,
        department VARCHAR(50) NOT NULL,
        salary NUMERIC(10, 2) NOT NULL,
        hired_date DATE NOT NULL
    );
"""

_CREATE_TRANSACTIONS = """
    CREATE TABLE transactions (
        id SERIAL PRIMARY KEY,
        employee_id INT REFERENCES employees(id) ON DELETE CASCADE,
        category VARCHAR(50) NOT NULL,
        amount NUMERIC(10, 2) NOT NULL,
        department VARCHAR(50) NOT NULL,
        transaction_date DATE NOT NULL
    );
"""

_INSERT_EMPLOYEE = """
    INSERT INTO employees (name, role, department, salary, hired_date)
    VALUES ($1, $2, $3, $4, $5) RETURNING id;
"""

_INSERT_TRANSACTION = """
    INSERT INTO transactions
        (employee_id, category, amount, department, transaction_date)
    VALUES ($1, $2, $3, $4, $5);
"""

# (name, role, department, salary, hired_date)
_EMPLOYEES = (
    (
        "Alice Smith",
        "Engineering Lead",
        "Engineering",
        125000.00,
        datetime.date(2022, 3, 15),
    ),
    (
        "Bob Jones",
        "Senior Software Engineer",
        "Engineering",
        105000.00,
        datetime.date(2023, 1, 10),
    ),
    (
        "Charlie Brown",
        "Financial Analyst",
        "Finance",
        85000.00,
        datetime.date(2021, 6, 20),
    ),
    ("Diana Prince", "HR Director", "HR", 95000.00, datetime.date(2020, 11, 1)),
    (
        "Evan Wright",
        "Marketing Specialist",
        "Marketing",
        72000.00,
        datetime.date(2024, 2, 14),
    ),
)

# (index into _EMPLOYEES, category, amount, department, transaction_date)
_TRANSACTIONS = (
    (0, "Hardware Upgrade", 1450.00, "Engineering", datetime.date(2026, 3, 1)),
    (
        1,
        "Cloud Subscriptions",
        520.00,
        "Engineering",
        datetime.date(2026, 3, 5),
    ),
    (
        2,
        "Financial Audit Tools",
        3200.00,
        "Finance",
        datetime.date(2026, 2, 28),
    ),
    (0, "Conference Pass", 899.00, "Engineering", datetime.date(2026, 3, 10)),
    (3, "Recruiting Platform", 1200.00, "HR", datetime.date(2026, 3, 12)),
    (4, "Ad Campaign Run", 4500.00, "Marketing", datetime.date(2026, 3, 15)),
)


async def _recreate_tables(connection: asyncpg.Connection) -> None:
    """Drops and recreates both demo tables."""
    await connection.execute("DROP TABLE IF EXISTS transactions CASCADE;")
    await connection.execute("DROP TABLE IF EXISTS employees CASCADE;")
    await connection.execute(_CREATE_EMPLOYEES)
    await connection.execute(_CREATE_TRANSACTIONS)


async def _insert_rows(connection: asyncpg.Connection) -> None:
    """Inserts the sample employees, then their transactions."""
    employee_ids = []
    for employee in _EMPLOYEES:
        employee_ids.append(
            await connection.fetchval(_INSERT_EMPLOYEE, *employee)
        )
    for employee_index, *transaction in _TRANSACTIONS:
        await connection.execute(
            _INSERT_TRANSACTION, employee_ids[employee_index], *transaction
        )


async def seed_database() -> None:
    """Connects as the admin user and recreates the demo data."""
    print("Connecting to PostgreSQL...")
    connection = await db.connect_as_admin()
    try:
        print("Recreating tables...")
        await _recreate_tables(connection)
        print("Seeding employees and transactions...")
        await _insert_rows(connection)
        print("Database seeded with employees and transactions.")
    finally:
        await connection.close()


def main() -> None:
    """Runs the seeding."""
    asyncio.run(seed_database())


if __name__ == "__main__":
    main()
