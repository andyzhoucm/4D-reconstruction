set -euo pipefail
for d in 0057 0080 shuffle03 cut2/0080 cut3/0080 multi/0057 multi/shuffle03 recover/0057 recover/shuffle03 deck/shuffle03 stock/shuffle03 bag/0057 edges/shuffle03; do (cd "$d"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS; sha256sum -c --quiet SHA256SUMS; echo "$d verified"); done
