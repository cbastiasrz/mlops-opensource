# Backup & Restore Runbook

This runbook documents how to create verifiable backups, execute safe non-destructive restore drills, and perform full disaster recovery for the MLOps platform's stateful components:

- **PostgreSQL** (`mlflow_db` for MLflow tracking/registry metadata, `prefect_db` for Prefect orchestration history)
- **MinIO** (`mlflow-artifacts` for serialized models/artifacts, `dvc-storage` for DVC-versioned datasets)

---

## 1. Backup Layout & Integrity Guarantees

Running `infra/scripts/backup.sh` creates a timestamped directory under `${BACKUP_DIR:-backups}/<YYYYMMDD_HHMMSS>` (or a custom path via `--output-dir`):

```text
backups/20261202_213000/
├── manifest.sha256
├── postgres/
│   ├── mlflow_db.sql.gz
│   └── prefect_db.sql.gz
└── minio/
    ├── mlflow-artifacts/
    └── dvc-storage/
```

Security and reproducibility properties:
- Uses the exact pinned `minio-init` MinIO client (`mc`) image resolved from `infra/docker-compose.yml` (no `:latest` tags).
- Runs the ephemeral `mc` container with the host user's `UID:GID` (no `chmod 777` and no root-owned files left behind).
- Credentials are read strictly from `infra/.env` at runtime and never written into backup directories or committed to Git.
- Generates `manifest.sha256` covering every backed-up SQL dump and MinIO object.

---

## 2. Creating a Backup

### Ad-hoc Backup

```bash
./infra/scripts/backup.sh
```

Or specify a deterministic destination directory:

```bash
./infra/scripts/backup.sh --output-dir /var/backups/mlops/manual_snapshot
```

### Scheduled Backups (Cron Example)

Schedule daily off-peak backups at `02:30 UTC` and retain the last 14 snapshots:

```cron
30 2 * * * cd /path/to/mlops-opensource && BACKUP_DIR=/var/backups/mlops ./infra/scripts/backup.sh >> /var/log/mlops-backup.log 2>&1
0 3 * * * find /var/backups/mlops -mindepth 1 -maxdepth 1 -type d -mtime +14 -exec rm -rf {} +
```

> **Off-host copy recommendation**: Synchronize `/var/backups/mlops` to an encrypted remote location (e.g., external S3 bucket or restic/borg repository) to survive host disk failure.

---

## 3. Non-Destructive Restore Verification Drill

Regularly validate backup usability without touching live production databases or buckets:

```bash
./infra/scripts/restore.sh \
  --backup-dir backups/<YYYYMMDD_HHMMSS> \
  --verify-drill
```

What `--verify-drill` verifies:
1. Validates every file against `manifest.sha256` (`sha256sum -c`).
2. Creates a temporary PostgreSQL database `mlflow_db_restore_drill` (always dropped via `EXIT` trap cleanup).
3. Restores `postgres/mlflow_db.sql.gz` into `mlflow_db_restore_drill`.
4. Asserts exact row-count parity for `experiments`, `runs`, `registered_models`, and `model_versions` against the live `mlflow_db`.
5. Validates `postgres/prefect_db.sql.gz` gzip integrity.
6. Compares all backed-up objects in `minio/mlflow-artifacts` (including `MLmodel` artifacts) and `minio/dvc-storage` (including `files/md5/` objects) against live MinIO buckets.

---

## 4. Targeted & Full Disaster Recovery

### 4.1 Targeted Database Restore

Restore a specific dump into an empty or recreated target database:

```bash
./infra/scripts/restore.sh \
  --backup-dir backups/<YYYYMMDD_HHMMSS> \
  --target-db mlflow_db \
  --dump-file postgres/mlflow_db.sql.gz
```

### 4.2 MinIO Buckets Restore Only

Mirror backed-up buckets back into MinIO (creates buckets if missing):

```bash
./infra/scripts/restore.sh \
  --backup-dir backups/<YYYYMMDD_HHMMSS> \
  --restore-minio
```

### 4.3 Full Disaster Recovery Procedure

Use this sequence when recovering onto a fresh host or after unrecoverable volume corruption:

1. **Provision environment configuration**:
   Restore `infra/.env` from your secrets manager (never from Git) or initialize via `make env-init` with the target credentials.

2. **Start core storage services only** (avoid starting `mlflow`, `prefect-server`, `prefect-worker`, and `serving` before data is restored):
   ```bash
   docker compose --env-file infra/.env -f infra/docker-compose.yml up -d postgres minio minio-init
   ```

3. **Verify backup integrity** before importing:
   ```bash
   (cd backups/<YYYYMMDD_HHMMSS> && sha256sum -c manifest.sha256)
   ```

4. **Drop and recreate clean application databases** (if recovering over an existing Postgres volume):
   ```bash
   docker compose --env-file infra/.env -f infra/docker-compose.yml exec -T postgres \
     psql -U "${POSTGRES_USER}" -d postgres \
     -c "DROP DATABASE IF EXISTS mlflow_db WITH (FORCE); CREATE DATABASE mlflow_db;" \
     -c "DROP DATABASE IF EXISTS prefect_db WITH (FORCE); CREATE DATABASE prefect_db;"
   ```

5. **Restore PostgreSQL databases and MinIO buckets**:
   ```bash
   ./infra/scripts/restore.sh \
     --backup-dir backups/<YYYYMMDD_HHMMSS> \
     --target-db mlflow_db \
     --dump-file postgres/mlflow_db.sql.gz \
     --restore-minio

   ./infra/scripts/restore.sh \
     --backup-dir backups/<YYYYMMDD_HHMMSS> \
     --target-db prefect_db \
     --dump-file postgres/prefect_db.sql.gz
   ```

6. **Bring up the full platform and verify health**:
   ```bash
   make up
   make serving-health
   ```

7. **Run a post-recovery verification drill**:
   ```bash
   ./infra/scripts/restore.sh \
     --backup-dir backups/<YYYYMMDD_HHMMSS> \
     --verify-drill
   ```
