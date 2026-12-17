set -euo pipefail
for d in 0080 0057 0094 shuffle03 slot/0080 solid/0080 release/0080 release/0094 withdraw/0080 elastic/0080 fruit2/0094 bag2/0057 cards2/shuffle03; do (cd "$d"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS; sha256sum -c --quiet SHA256SUMS; echo "$d verified"); done
