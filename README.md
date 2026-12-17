# MySQL vs. MongoDB Database Benchmark

An academic benchmarking project comparing MySQL/InnoDB and MongoDB/WiredTiger
on dataset volumes from 100,000 to 10 million rows.

## Phase 1: Docker Environment

The project uses Docker Compose to run both database engines with identical
resource limits:

- 2 CPU cores per database container
- 4 GB memory per database container
- MySQL 8.0 on host port `3308`
- MongoDB Community Edition on host port `27017`

## Local Setup

1. Copy the credential template:

   ```bash
   cp .env.example .env
   ```

2. Replace the example values in `.env`.

3. Start both database containers:

   ```bash
   docker compose up -d
   ```

4. Verify container status:

   ```bash
   docker compose ps
   ```

Data files and Docker volumes are intentionally excluded from Git.
