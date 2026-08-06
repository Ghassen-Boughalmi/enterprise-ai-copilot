# Enterprise Security & Expense Policy 2026

## 1. Remote Work & Security Protocols
All engineers accessing internal services must connect through the corporate WireGuard VPN. 
API keys and production database credentials must never be committed to repository codebases; 
they must be loaded securely via environment variables or AWS Secrets Manager.

## 2. Travel and Hardware Expenses
Employees receive a annual home office budget of $1,500 USD for hardware upgrades. 
Expense reports must be submitted via the internal portal within 30 days of purchase along with itemized receipts. 
Reimbursements for travel expenses above $500 require prior written approval from the department VP.

## 3. Incident Response Protocol
In the event of a suspected security breach, notify the security team immediately at security@company.internal or raise a priority-1 incident ticket in Jira.