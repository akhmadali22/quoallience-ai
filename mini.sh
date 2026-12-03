#!/bin/bash

# JSON Minifier menggunakan Python

if [ -z "$1" ]; then
    echo "Penggunaan: ./minify_json.sh input.json [output.json]"
    exit 1
fi

INPUT="$1"
OUTPUT="${2:-${INPUT%.*}.min.json}"

if [ ! -f "$INPUT" ]; then
    echo "Error: File tidak ditemukan: $INPUT"
    exit 1
fi

echo "Memproses JSON..."
echo "Input : $INPUT"
echo "Output: $OUTPUT"

python3 - "$INPUT" "$OUTPUT" <<'PYTHON'
import json
import sys
import os

input_file = sys.argv[1]
output_file = sys.argv[2]

try:
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, separators=(',', ':'), ensure_ascii=False)

    original_size = os.path.getsize(input_file)
    minified_size = os.path.getsize(output_file)
    reduction = (1 - minified_size / original_size) * 100 if original_size else 0

    print("\nMinify berhasil!")
    print(f"Ukuran awal : {original_size / 1024 / 1024:.2f} MB")
    print(f"Ukuran akhir: {minified_size / 1024 / 1024:.2f} MB")
    print(f"Pengurangan : {reduction:.2f}%")

except json.JSONDecodeError as e:
    print(f"Error JSON tidak valid: {e}")
    sys.exit(1)
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)
PYTHON