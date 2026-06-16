import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // Applied to process.env before any test module loads, so the app's
    // cached settings (CORS, rate limit) pick these up at import time.
    env: {
      RATE_LIMIT: "100000/minute",
      LANGCHAIN_TRACING_V2: "false",
      APP_ENV: "test",
    },
  },
});
