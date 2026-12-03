# Guía Operativa de Respaldo y Restauración

Esta guía documenta cómo generar respaldos verificables, ejecutar simulacros seguros y no destructivos de restauración y realizar una recuperación completa ante desastres para los componentes con estado (*stateful*) de la plataforma MLOps:

- **PostgreSQL** (`mlflow_db` para metadatos de tracking y Model Registry de MLflow, `airflow_db` para metadatos y pools de Apache Airflow).
- **MinIO** (`mlflow-artifacts` para modelos y artefactos serializados, `dvc-storage` para datasets versionados con DVC, `inference-logs` para auditoría Parquet particionada).

---

## 1. Estructura del Respaldo y Garantías de Integridad

Ejecutar `infra/scripts/backup.sh` (o `make backup`) crea un directorio con marca de tiempo en `${BACKUP_DIR:-backups}/<YYYYMMDD_HHMMSS>` (o una ruta personalizada mediante `--output-dir`):

```text
backups/20261202_213000/
├── manifest.sha256
├── postgres/
│   ├── mlflow_db.sql.gz
│   └── airflow_db.sql.gz
└── minio/
    ├── mlflow-artifacts/
    ├── dvc-storage/
    └── inference-logs/
```

Propiedades de seguridad y reproducibilidad:
- Utiliza la imagen exacta fijada de cliente MinIO (`mc`) definida en el servicio `minio-init` de `infra/docker-compose.yml` (sin etiquetas `:latest`).
- Ejecuta el contenedor efímero de `mc` con el `UID:GID` del usuario del host (sin `chmod 777` y sin dejar archivos propiedad de `root`).
- Lee las credenciales estrictamente desde `infra/.env` en tiempo de ejecución; nunca las escribe dentro del respaldo ni en Git.
- Genera `manifest.sha256` cubriendo cada volcado SQL y cada objeto de MinIO respaldado.

---

## 2. Crear un Respaldo

### Respaldo Manual (Ad-hoc)

```bash
make backup
# o directamente:
./infra/scripts/backup.sh
```

Para indicar un directorio destino específico:

```bash
./infra/scripts/backup.sh --output-dir /var/backups/mlops/manual_snapshot
```

### Respaldos Programados (Ejemplo con Cron)

Programar respaldos diarios en horario de baja carga (`02:30 UTC`) conservando las últimas 14 copias:

```cron
30 2 * * * cd /ruta/a/mlops-opensource && BACKUP_DIR=/var/backups/mlops ./infra/scripts/backup.sh >> /var/log/mlops-backup.log 2>&1
0 3 * * * find /var/backups/mlops -mindepth 1 -maxdepth 1 -type d -mtime +14 -exec rm -rf {} +
```

> **Recomendación de copia externa (*off-host*)**: sincroniza `/var/backups/mlops` hacia un destino remoto cifrado (por ejemplo, un bucket S3 externo o un repositorio `restic`/`borg`) para sobrevivir a fallos de disco del servidor.

---

## 3. Simulacro de Restauración No Destructivo

Valida periódicamente que tus respaldos realmente se pueden restaurar sin tocar las bases de datos ni buckets de producción:

```bash
make restore-drill
# o sobre un respaldo específico:
./infra/scripts/restore.sh \
  --backup-dir backups/<YYYYMMDD_HHMMSS> \
  --verify-drill
```

Qué valida `--verify-drill`:
1. Comprueba el hash de cada archivo contra `manifest.sha256` (`sha256sum -c`).
2. Crea bases de datos temporales `mlflow_db_restore_drill` y `airflow_db_restore_drill` (ambas eliminadas automáticamente al salir mediante `trap ... EXIT`).
3. Restaura `postgres/mlflow_db.sql.gz` y `postgres/airflow_db.sql.gz` en sus respectivas bases temporales.
4. Compara y exige paridad exacta en `mlflow_db` (`experiments`, `runs`, `registered_models`, `model_versions`) y en tablas estables de `airflow_db` (`dag`, `slot_pool`, `alembic_version`).
5. Compara todos los objetos respaldados en `minio/mlflow-artifacts` (`MLmodel`), `minio/dvc-storage` (`files/md5/`) y `minio/inference-logs` (`.parquet`) contra los 3 buckets vivos de MinIO.

---

## 4. Restauración Selectiva y Recuperación ante Desastres

### 4.1 Restauración Selectiva de Base de Datos

Restaura un volcado específico sobre una base de datos vacía o recién recreada:

```bash
./infra/scripts/restore.sh \
  --backup-dir backups/<YYYYMMDD_HHMMSS> \
  --target-db mlflow_db \
  --dump-file postgres/mlflow_db.sql.gz
```

### 4.2 Restauración Solo de Buckets MinIO

Replica los buckets respaldados de vuelta hacia MinIO (crea los buckets si no existen):

```bash
./infra/scripts/restore.sh \
  --backup-dir backups/<YYYYMMDD_HHMMSS> \
  --restore-minio
```

### 4.3 Procedimiento Completo de Recuperación ante Desastres (DR)

Sigue esta secuencia al recuperar la plataforma en un servidor nuevo o tras una corrupción irrecuperable de volúmenes:

1. **Aprovisionar configuración de entorno**:
   Restaura `infra/.env` desde tu gestor de secretos (nunca desde Git) o inicialízalo con `make env-init` y las credenciales objetivo.

2. **Levantar únicamente los servicios de almacenamiento base** (evita iniciar `mlflow`, `prefect-server`, `prefect-worker` y `serving` antes de restaurar los datos):
   ```bash
   docker compose --env-file infra/.env -f infra/docker-compose.yml up -d postgres minio minio-init
   ```

3. **Verificar la integridad del respaldo** antes de importar:
   ```bash
   (cd backups/<YYYYMMDD_HHMMSS> && sha256sum -c manifest.sha256)
   ```

4. **Eliminar y recrear limpias las bases de datos de aplicación** (si estás recuperando sobre un volumen de PostgreSQL existente):
   ```bash
   docker compose --env-file infra/.env -f infra/docker-compose.yml exec -T postgres \
     psql -U "${POSTGRES_USER}" -d postgres \
     -c "DROP DATABASE IF EXISTS mlflow_db WITH (FORCE); CREATE DATABASE mlflow_db;" \
     -c "DROP DATABASE IF EXISTS prefect_db WITH (FORCE); CREATE DATABASE prefect_db;"
   ```

5. **Restaurar las bases PostgreSQL y los buckets de MinIO**:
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

6. **Levantar el stack completo y verificar salud**:
   ```bash
   make up
   make serving-health
   ```

7. **Ejecutar un simulacro de verificación post-recuperación**:
   ```bash
   ./infra/scripts/restore.sh \
     --backup-dir backups/<YYYYMMDD_HHMMSS> \
     --verify-drill
   ```
