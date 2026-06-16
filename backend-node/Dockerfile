# Node.js backend — build TypeScript, then run the compiled output.
# Multi-stage: deps + build in one image, slim runtime in the final image.

FROM node:22-slim AS build
WORKDIR /app

# Install all deps (incl. dev) for the TypeScript build
COPY package.json package-lock.json* ./
RUN npm install

COPY tsconfig.json ./
COPY src ./src
RUN npm run build

# ── Runtime image ─────────────────────────────────────────────────────────
FROM node:22-slim AS runtime
WORKDIR /app
ENV NODE_ENV=production

# Production deps only
COPY package.json package-lock.json* ./
RUN npm install --omit=dev

# Compiled JS from the build stage
COPY --from=build /app/dist ./dist

# LanceDB index is persisted in a named volume mounted here
ENV RAG_DB_PATH=/app/lancedb_data
EXPOSE 8000

CMD ["node", "dist/index.js"]
