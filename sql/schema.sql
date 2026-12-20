PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS monthly_usage;
DROP TABLE IF EXISTS subscribers;
DROP TABLE IF EXISTS agents;
DROP TABLE IF EXISTS plans;

CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY,
    plan_name TEXT NOT NULL,
    line TEXT NOT NULL CHECK (line IN ('mobile', 'broadband')),
    monthly_price_inr INTEGER NOT NULL,
    data_cap_gb INTEGER NOT NULL
);

CREATE TABLE agents (
    agent_id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    city TEXT NOT NULL,
    hours_before REAL NOT NULL,
    hours_after REAL NOT NULL
);

CREATE TABLE subscribers (
    subscriber_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    phone TEXT NOT NULL,
    city TEXT NOT NULL,
    plan_id TEXT NOT NULL REFERENCES plans(plan_id),
    contract TEXT NOT NULL CHECK (contract IN ('month-to-month', 'one-year', 'two-year')),
    tenure_months INTEGER NOT NULL CHECK (tenure_months >= 1),
    monthly_charges_inr INTEGER NOT NULL CHECK (monthly_charges_inr > 0),
    total_billed_inr INTEGER NOT NULL,
    support_calls_30d INTEGER NOT NULL CHECK (support_calls_30d >= 0),
    autopay TEXT NOT NULL CHECK (autopay IN ('Yes', 'No')),
    signup_date TEXT NOT NULL,
    last_updated TEXT NOT NULL,
    cancellation_reason TEXT,
    retention_offer_declined INTEGER NOT NULL CHECK (retention_offer_declined IN (0, 1)),
    churned INTEGER NOT NULL CHECK (churned IN (0, 1)),
    plan_was_fixed INTEGER NOT NULL DEFAULT 0,
    billing_mismatch_flag INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE monthly_usage (
    subscriber_id TEXT NOT NULL REFERENCES subscribers(subscriber_id),
    month TEXT NOT NULL,
    data_gb REAL NOT NULL,
    PRIMARY KEY (subscriber_id, month)
);

CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY,
    subscriber_id TEXT NOT NULL REFERENCES subscribers(subscriber_id),
    created_at TEXT NOT NULL,
    category TEXT NOT NULL,
    channel TEXT NOT NULL,
    priority TEXT NOT NULL,
    city TEXT NOT NULL,
    agent_id TEXT NOT NULL REFERENCES agents(agent_id),
    resolution_hours REAL,
    text TEXT NOT NULL
);

CREATE INDEX idx_subscribers_city_contract ON subscribers(city, contract);
CREATE INDEX idx_tickets_subscriber ON tickets(subscriber_id);
CREATE INDEX idx_tickets_category_channel ON tickets(category, channel);
