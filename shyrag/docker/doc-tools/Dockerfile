# syntax=docker/dockerfile:1.7

FROM node:24.21.0-trixie-slim AS node

FROM python:3.12.12-slim-trixie AS rhwp
ADD --checksum=sha256:9283dd9ecd3182ddb50eeba9a2f26d2d23b5386e39defb081e52a3706916e65d \
    https://github.com/edwardkim/rhwp/releases/download/v0.9.1/rhwp-v0.9.1-linux-x86_64.tar.gz /tmp/rhwp.tgz
RUN tar -xzf /tmp/rhwp.tgz -C /opt && pip install --no-cache-dir fonttools==4.60.1 brotli==1.2.0
RUN <<EOF python
import hashlib, io, json, urllib.request
from pathlib import Path
from fontTools.ttLib import TTFont

NOTO = "https://cdn.jsdelivr.net/gh/edwardkim/rhwp@7d06d5c706f1d89f1662e739abf2b1b25d2a98e4/assets/fonts/"
FONTS = {
    NOTO + "NotoSansKR-Regular.woff2": "d1bf8649914a4fe9477a8735bf056383e44e466141fb3d61897252e06d900c1a",
    NOTO + "NotoSansKR-Bold.woff2": "dab3d492daa687386292cff1499225db580f931f800ee0d124eb0636378c6020",
    NOTO + "NotoSansKR-ExtraLight.woff2": "3b5cac6af73fd94fa91ded10f6cfc54c7ce52189986fe7ca6fd457208f1d3673",
    "https://cdn.jsdelivr.net/npm/@fontsource/nanum-myeongjo@5.3.0/files/nanum-myeongjo-0-800-normal.woff":
        "655380dcf19042e65901a659596314cc0f381565c8e2c53328ad6c53a4477e79",
}
for url, sha in FONTS.items():
    src = urllib.request.urlopen(url).read()
    assert hashlib.sha256(src).hexdigest() == sha, url
    font = TTFont(io.BytesIO(src))
    font.flavor = None
    buf = io.BytesIO()
    font.save(buf)
    native = buf.getvalue()
    d = Path("/opt/rhwp-webfonts", hashlib.sha256(url.encode()).hexdigest())
    d.mkdir(parents=True)
    (d / "font.otf").write_bytes(native)
    (d / "resource.json").write_text(json.dumps({
        "url": url,
        "sourceSha256": sha,
        "nativeSha256": hashlib.sha256(native).hexdigest(),
        "nativeBytes": len(native),
    }))
EOF

FROM python:3.12.12-slim-trixie

RUN apt-get update \
 && apt-get install -y --no-install-recommends libreoffice-writer-nogui fonts-nanum libfontconfig1 libfreetype6 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=rhwp /opt/rhwp /opt/rhwp
COPY --from=rhwp /opt/rhwp-webfonts /opt/rhwp-webfonts
RUN ln -s /opt/rhwp/rhwp /usr/local/bin/rhwp && rhwp --version

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm

ENV LANG=C.UTF-8 \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=UTC \
    RHWP_WEBFONT_CACHE=/opt/rhwp-webfonts \
    RHWP_WEBFONT_OFFLINE=1 \
    KORDOC_OFFLINE=1 \
    DOC_TOOLS_PORT=8005

RUN useradd --create-home --uid 10001 rag
WORKDIR /srv/doc-tools

COPY --chown=rag:rag hwp_parser/package.json hwp_parser/package-lock.json ./hwp_parser/
RUN npm ci --prefix hwp_parser --omit=dev --no-audit --no-fund && npm cache clean --force

COPY --chown=rag:rag hwp_parser/hwp_parse.mjs ./hwp_parser/
COPY --chown=rag:rag server.py ./

USER rag
EXPOSE 8005
CMD ["python3", "/srv/doc-tools/server.py"]
