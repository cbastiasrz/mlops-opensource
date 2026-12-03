# Guía de Respaldo y Restauración

En Docker, la mayoría de los contenedores (Gateway, Runtimes, Airflow, MLflow) son desechables: si se borran, los vuelves a levantar con `make up`. **Lo único que realmente necesitas respaldar son los datos con estado (*stateful*)**:

1. **PostgreSQL** (base de datos relacional):
   - `mlflow_db`: experimentos, métricas, parámetros y versiones del Model Registry.
   - `airflow_db`: historial de DAGs, conexiones cifradas y pools de recursos.
2. **MinIO** (almacenamiento de objetos compatible con S3):
   - `mlflow-artifacts`: archivos físicos de los modelos entrenados (`MLmodel`, pesos `.onnx`, etc.).
   - `dvc-storage`: datasets versionados con DVC.
   - `inference-logs`: archivos Parquet con el historial de predicciones para auditoría y drift.

> **Importante**: respalda también tu archivo `infra/.env` (en un gestor de secretos seguro, nunca en Git), ya que contiene `AIRFLOW_FERNET_KEY` necesaria para descifrar las conexiones guardadas en `airflow_db`.

---

## 1. Qué contiene un respaldo

Al ejecutar `make backup` (o `./infra/scripts/backup.sh`), se crea una carpeta con fecha y hora en `backups/<YYYYMMDD_HHMMSS>`:

```text
backups/20261202_213000/
├── manifest.sha256              # Huella digital SHA-256 de cada archivo (para detectar corrupción)
├── postgres/
│   ├── mlflow_db.sql.gz         # Volcado SQL comprimido de MLflow
│   └── airflow_db.sql.gz        # Volcado SQL comprimido de Airflow
└── minio/
    ├── mlflow-artifacts/        # Copia completa del bucket de modelos
    ├── dvc-storage/             # Copia completa del bucket de datasets DVC
    └── inference-logs/          # Copia completa del bucket Parquet de auditoría
```

Detalles de seguridad del script:
- Usa la misma imagen exacta del cliente `mc` fijada en `infra/docker-compose.yml` (nunca `:latest`).
- Escribe los archivos con tu usuario del host (`UID:GID`) para no dejar carpetas bloqueadas como `root`.
- Lee las credenciales desde `infra/.env` solo mientras corre y nunca las guarda dentro del respaldo.

---

## 2. Cómo crear un respaldo

### Respaldo manual
```bash
make backup
```

Si prefieres elegir la carpeta destino:
```bash
./infra/scripts/backup.sh --output-dir /var/backups/mlops/snapshot_manual
```

### Respaldos automáticos diarios (ejemplo con `cron`)
Puedes programar un respaldo diario a las `02:30 UTC` y borrar automáticamente los que tengan más de 14 días:

```cron
30 2 * * * cd /ruta/a/mlops-opensource && BACKUP_DIR=/var/backups/mlops ./infra/scripts/backup.sh >> /var/log/mlops-backup.log 2>&1
0 3 * * * find /var/backups/mlops -mindepth 1 -maxdepth 1 -type d -mtime +14 -exec rm -rf {} +
```

> **Consejo práctico**: guarda además una copia fuera del servidor (por ejemplo, en un bucket S3 externo o con `restic`/`borg`) para protegerte si falla el disco físico.

---

## 3. Simulacro seguro de restauración (sin tocar tus datos vivos)

Un respaldo que nunca se probó no garantiza nada. Para comprobar que tu último respaldo realmente sirve **sin afectar los servicios activos**:

```bash
make restore-drill
```

O sobre una carpeta específica:
```bash
./infra/scripts/restore.sh --backup-dir backups/<YYYYMMDD_HHMMSS> --verify-drill
```

¿Qué hace exactamente `--verify-drill`?
1. Verifica con `sha256sum -c manifest.sha256` que ningún archivo esté corrupto.
2. Crea dos bases de datos temporales (`mlflow_db_restore_drill` y `airflow_db_restore_drill`) y restaura ahí los volcados `.sql.gz`.
3. Compara fila por fila el conteo de tablas clave de MLflow (`experiments`, `runs`, `registered_models`, `model_versions`) y tablas estables de Airflow (`dag`, `slot_pool`, `alembic_version`) contra las bases reales.
4. Compara todos los objetos respaldados de los 3 buckets de MinIO contra los buckets vivos.
5. Elimina automáticamente las dos bases temporales al terminar (incluso si ocurre un error).

---

## 4. Restauración real y recuperación ante desastres

### Restaurar solo una base de datos específica
```bash
./infra/scripts/restore.sh \
  --backup-dir backups/<YYYYMMDD_HHMMSS> \
  --target-db mlflow_db \
  --dump-file postgres/mlflow_db.sql.gz
```

### Restaurar solo los buckets de MinIO
```bash
./infra/scripts/restore.sh \
  --backup-dir backups/<YYYYMMDD_HHMMSS> \
  --restore-minio
```

### Recuperación completa en un servidor nuevo (paso a paso)

1. **Recuperar `infra/.env`** desde tu gestor de secretos (con la misma `AIRFLOW_FERNET_KEY` si quieres conservar las conexiones cifradas de Airflow) o crearlo con `make env-init`.
2. **Levantar solo PostgreSQL y MinIO** (antes de encender MLflow, Airflow o el Gateway):
   ```bash
   docker compose --env-file infra/.env -f infra/docker-compose.yml up -d postgres minio minio-init
   ```
3. **Verificar integridad del respaldo**:
   ```bash
   (cd backups/<YYYYMMDD_HHMMSS> && sha256sum -c manifest.sha256)
   ```
4. **Limpiar y recrear las bases de aplicación** (solo si recuperas sobre un volumen PostgreSQL que ya tenía datos):
   ```bash
   set -a && source infra/.env && set +a
   docker compose --env-file infra/.env -f infra/docker-compose.yml exec -T postgres \
     psql -U "${POSTGRES_USER}" -d postgres \
     -c "DROP DATABASE IF EXISTS mlflow_db WITH (FORCE); CREATE DATABASE mlflow_db;" \
     -c "DROP DATABASE IF EXISTS airflow_db WITH (FORCE); CREATE DATABASE airflow_db;"
   ```
5. **Restaurar PostgreSQL y MinIO**:
   ```bash
   ./infra/scripts/restore.sh \
     --backup-dir backups/<YYYYMMDD_HHMMSS> \
     --target-db mlflow_db \
     --dump-file postgres/mlflow_db.sql.gz \
     --restore-minio

   ./infra/scripts/restore.sh \
     --backup-dir backups/<YYYYMMDD_HHMMSS> \
     --target-db airflow_db \
     --dump-file postgres/airflow_db.sql.gz
   ```
6. **Levantar toda la plataforma y comprobar salud**:
   ```bash
   make up
   make serving-health
   ```
7. **Confirmar la paridad con un simulacro final**:
   ```bash
   ./infra/scripts/restore.sh --backup-dir backups/<YYYYMMDD_HHMMSS> --verify-drill
   ```
