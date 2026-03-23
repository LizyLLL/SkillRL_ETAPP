#!/bin/bash
# 带自动重试的 Wikipedia Lucene 索引下载脚本
# 优先使用 aria2c（多线程加速），不可用时 fallback 到 wget
# 失败后自动重试，最多重试 100 次

set -o pipefail

URL="https://rgw.cs.uwaterloo.ca/pyserini/indexes/lucene-index.wikipedia-kilt-doc.20210421.f29307.tar.gz"
OUTPUT_DIR="/data/oss_bucket_0/ETAPP/Lucene"
LOG_FILE="/data/oss_bucket_0/ETAPP/download.log"
FILENAME="lucene-index.wikipedia-kilt-doc.20210421.f29307.tar.gz"
MAX_RETRIES=100
RETRY_WAIT=30

mkdir -p "$OUTPUT_DIR"

# --- 尝试安装 aria2c（如果不存在） ---
if ! command -v aria2c &>/dev/null; then
    echo "[$(date)] aria2c not found, attempting to install..." | tee -a "$LOG_FILE"
    if command -v apt-get &>/dev/null; then
        apt-get update -qq && apt-get install -y -qq aria2 2>&1 | tee -a "$LOG_FILE"
    elif command -v yum &>/dev/null; then
        yum install -y aria2 2>&1 | tee -a "$LOG_FILE"
    elif command -v conda &>/dev/null; then
        conda install -y -c conda-forge aria2 2>&1 | tee -a "$LOG_FILE"
    elif command -v pip &>/dev/null; then
        pip install aria2p 2>&1 | tee -a "$LOG_FILE"
    fi
fi

# --- 选择下载工具 ---
if command -v aria2c &>/dev/null; then
    USE_ARIA2=true
    echo "[$(date)] Using aria2c (multi-threaded download)" | tee -a "$LOG_FILE"
else
    USE_ARIA2=false
    echo "[$(date)] aria2c not available, using wget" | tee -a "$LOG_FILE"
fi

echo "[$(date)] Starting download with auto-retry (max $MAX_RETRIES retries)" | tee -a "$LOG_FILE"
echo "[$(date)] Target: $OUTPUT_DIR/$FILENAME" | tee -a "$LOG_FILE"

for i in $(seq 1 $MAX_RETRIES); do
    echo "[$(date)] Attempt $i / $MAX_RETRIES" | tee -a "$LOG_FILE"

    if [ "$USE_ARIA2" = true ]; then
        aria2c -x 16 -s 16 -k 1M \
            --continue=true \
            --max-tries=5 \
            --retry-wait=10 \
            --timeout=120 \
            --connect-timeout=60 \
            --max-file-not-found=5 \
            --lowest-speed-limit=10K \
            --auto-file-renaming=false \
            -o "$FILENAME" \
            -d "$OUTPUT_DIR" \
            "$URL" \
            2>&1 | tee -a "$LOG_FILE"
    else
        wget --continue \
            --timeout=120 \
            --waitretry=10 \
            --tries=5 \
            --progress=dot:mega \
            -O "$OUTPUT_DIR/$FILENAME" \
            "$URL" \
            2>&1 | tee -a "$LOG_FILE"
    fi

    DOWNLOAD_EXIT=${PIPESTATUS[0]}

    if [ $DOWNLOAD_EXIT -eq 0 ]; then
        # 验证文件大小（预期约 10.2GB = 10,900,000,000+ bytes）
        FILE_SIZE=$(stat -c%s "$OUTPUT_DIR/$FILENAME" 2>/dev/null || echo 0)
        if [ "$FILE_SIZE" -lt 10000000000 ]; then
            echo "[$(date)] File too small (${FILE_SIZE} bytes), download may be incomplete. Retrying..." | tee -a "$LOG_FILE"
            sleep $RETRY_WAIT
            continue
        fi

        echo "[$(date)] Download completed! File size: ${FILE_SIZE} bytes" | tee -a "$LOG_FILE"
        echo "[$(date)] Extracting index..." | tee -a "$LOG_FILE"

        cd "$OUTPUT_DIR"
        tar -xzf "$FILENAME"

        if [ $? -eq 0 ]; then
            mv lucene-index.wikipedia-kilt-doc.20210421.f29307/* .
            rm -rf lucene-index.wikipedia-kilt-doc.20210421.f29307
            rm -f "$FILENAME"
            echo "[$(date)] Extraction done! Index ready at: $OUTPUT_DIR" | tee -a "$LOG_FILE"
            ls -lh "$OUTPUT_DIR" | tee -a "$LOG_FILE"
        else
            echo "[$(date)] Extraction failed - tar.gz may be corrupted" | tee -a "$LOG_FILE"
        fi

        exit 0
    fi

    echo "[$(date)] Download failed (exit=$DOWNLOAD_EXIT). Waiting ${RETRY_WAIT}s before retry..." | tee -a "$LOG_FILE"
    sleep $RETRY_WAIT
done

echo "[$(date)] Max retries reached. Download incomplete." | tee -a "$LOG_FILE"
exit 1
