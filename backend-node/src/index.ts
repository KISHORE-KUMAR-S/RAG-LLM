import { app } from "./app.js";
import { startup } from "./startup.js";
import { setComponents, logger, ragRetriever } from "./state.js";

const PORT = parseInt(process.env.PORT ?? "8000", 10);

if (!process.env.VITEST) {
  startup()
    .then(() => {
      const server = app.listen(PORT, () => {
        logger.info(`Listening on port ${PORT}`);
      });

      const shutdown = () => {
        logger.info("Shutting down...");
        if (ragRetriever != null) ragRetriever.close();
        server.close(() => process.exit(0));
      };
      process.on("SIGTERM", shutdown);
      process.on("SIGINT", shutdown);
    })
    .catch((exc) => {
      logger.error(`Startup failed: ${exc}`, { error: String(exc) });
      process.exit(1);
    });
}

export { app, setComponents };
