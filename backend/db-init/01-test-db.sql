-- Runs once, when the db volume is first created: a separate database for the backend tests,
-- so pytest never touches the seeded development data.
CREATE DATABASE researchhub_test;
