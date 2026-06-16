import { Router } from "express";

import { buildHealth, errorBody } from "../state.js";

const router = Router();

router.get("/health", (_req, res) => {
  res.json(buildHealth());
});

router.get("/ready", (_req, res) => {
  const health = buildHealth();
  if (health.status !== "healthy") {
    res.status(503).json(errorBody("http_error", "Service is still initialising."));
    return;
  }
  res.json(health);
});

export default router;
