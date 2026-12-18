# Read-only Pi artifact. The task Python interpreter and grader stay separate.
FROM node:24.15.0-bookworm-slim AS sdk
WORKDIR /opt/pi
COPY harnesses/pi/package.json harnesses/pi/package-lock.json ./
RUN npm ci --omit=dev --ignore-scripts --no-fund --no-audit
COPY harnesses/pi/runner.ts ./
RUN mkdir bin && cp /usr/local/bin/node bin/node && node --check runner.ts
FROM scratch
COPY --from=sdk /opt/pi /opt/pi
COPY skill_rsi /opt/pi/skill_rsi
COPY skill_rsi/rollout/runners/pi.py /opt/pi/runner.py
CMD ["/usr/local/bin/python", "/opt/pi/runner.py"]
