import asyncio
from datetime import datetime
import asyncpg
from app.core.config import settings

async def seed_database():
    print("⏳ Connecting to PostgreSQL...")

    # Establish direct connection using settings
    conn = await asyncpg.connect(
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
        host=settings.POSTGRES_SERVER,
        port=settings.POSTGRES_PORT,
        database=settings.POSTGRES_DB
    )

    try:
        print("🧹 Cleaning up old tables if present...")
        await conn.execute("DROP TABLE IF EXISTS transactions CASCADE;")
        await conn.execute("DROP TABLE IF EXISTS employees CASCADE;")

        print("🏗️ Creating tables...")
        # Create Employees Table
        await conn.execute("""
            CREATE TABLE employees (
                id SERIAL PRIMARY KEY,
                name VARCHAR(100) NOT NULL,
                role VARCHAR(100) NOT NULL,
                department VARCHAR(50) NOT NULL,
                salary NUMERIC(10, 2) NOT NULL,
                hired_date DATE NOT NULL
            );
        """)

        # Create Transactions Table
        await conn.execute("""
            CREATE TABLE transactions (
                id SERIAL PRIMARY KEY,
                employee_id INT REFERENCES employees(id) ON DELETE CASCADE,
                category VARCHAR(50) NOT NULL,
                amount NUMERIC(10, 2) NOT NULL,
                department VARCHAR(50) NOT NULL,
                transaction_date DATE NOT NULL
            );
        """)

        print("🌱 Seeding employees...")
        employees_data = [
            ("Alice Smith", "Engineering Lead", "Engineering", 125000.00, datetime.strptime("2022-03-15", "%Y-%m-%d").date()),
            ("Bob Jones", "Senior Software Engineer", "Engineering", 105000.00, datetime.strptime("2023-01-10", "%Y-%m-%d").date()),
            ("Charlie Brown", "Financial Analyst", "Finance", 85000.00, datetime.strptime("2021-06-20", "%Y-%m-%d").date()),
            ("Diana Prince", "HR Director", "HR", 95000.00, datetime.strptime("2020-11-01", "%Y-%m-%d").date()),
            ("Evan Wright", "Marketing Specialist", "Marketing", 72000.00, datetime.strptime("2024-02-14", "%Y-%m-%d").date())
        ]

        employee_ids = []
        for emp in employees_data:
            emp_id = await conn.fetchval(
                """
                INSERT INTO employees (name, role, department, salary, hired_date)
                VALUES ($1, $2, $3, $4, $5) RETURNING id;
                """,
                emp[0], emp[1], emp[2], emp[3], emp[4]
            )
            employee_ids.append(emp_id)

        print("🌱 Seeding transactions...")
        transactions_data = [
            (employee_ids[0], "Hardware Upgrade", 1450.00, "Engineering", datetime.strptime("2026-03-01", "%Y-%m-%d").date()),
            (employee_ids[1], "Cloud Subscriptions", 520.00, "Engineering", datetime.strptime("2026-03-05", "%Y-%m-%d").date()),
            (employee_ids[2], "Financial Audit Tools", 3200.00, "Finance", datetime.strptime("2026-02-28", "%Y-%m-%d").date()),
            (employee_ids[0], "Conference Pass", 899.00, "Engineering", datetime.strptime("2026-03-10", "%Y-%m-%d").date()),
            (employee_ids[3], "Recruiting Platform", 1200.00, "HR", datetime.strptime("2026-03-12", "%Y-%m-%d").date()),
            (employee_ids[4], "Ad Campaign Run", 4500.00, "Marketing", datetime.strptime("2026-03-15", "%Y-%m-%d").date())
        ]

        for tx in transactions_data:
            await conn.execute(
                """
                INSERT INTO transactions (employee_id, category, amount, department, transaction_date)
                VALUES ($1, $2, $3, $4, $5);
                """,
                tx[0], tx[1], tx[2], tx[3], tx[4]
            )

        print("✅ Database successfully seeded with employees and transactions!")

    finally:
        await conn.close()

if __name__ == "__main__":
    asyncio.run(seed_database())