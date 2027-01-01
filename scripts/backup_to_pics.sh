#!/usr/bin/env bash
# Copy the /tmp working tree to the durable pics volume.
# Competition data is included in the backup and stays gitignored.
set -euo pipefail

SRC="${RENT_WORK_DIR:-/tmp/kaggle-predict-rental-price}"
DST="${RENT_BACKUP_DIR:-/Volumes/pics/kaggle/rent}"
if [[ ! -d "$SRC" ]]; then
  echo "backup failed: missing source $SRC" >&2
  exit 1
fi
if [[ ! -d "$(dirname "$DST")" ]]; then
  echo "backup failed: pics volume not mounted" >&2
  exit 1
fi

mkdir -p "$DST"
# Fold model dumps are large and slow to copy onto the pics volume.
# OOF/test CSVs, submissions, logs, and source are enough to resume.
rsync -a \
  --exclude '._*' \
  --exclude '.DS_Store' \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '.ipynb_checkpoints/' \
  --exclude 'oof/*_fold*' \
  "$SRC"/ "$DST"/

echo "$(date '+%Y-%m-%d %H:%M:%S') backup $SRC -> $DST"
