#!/usr/bin/env bash
# 按 tools/sources.json 固定的 commit 拉取六个框架的源码（浅克隆）。
# 用法: tools/fetch_sources.sh [目标目录，默认 ./sources]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="${1:-sources}"
mkdir -p "$dest"
python3 -c 'import json,sys
for d, s in json.load(open(sys.argv[1])).items(): print(d, s["repo"], s["sha"])' "$here/sources.json" |
while read -r dir repo sha; do
  export GIT_LFS_SKIP_SMUDGE=1
  git init -q "$dest/$dir"
  git -C "$dest/$dir" fetch -q --depth 1 "https://github.com/$repo.git" "$sha"
  git -C "$dest/$dir" checkout -q FETCH_HEAD
  echo "$dir @ $(git -C "$dest/$dir" rev-parse HEAD)"
done
