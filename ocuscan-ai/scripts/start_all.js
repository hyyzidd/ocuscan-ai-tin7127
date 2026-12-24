/**
 * Unified launcher for OcuScan AI Cloud API, Web Dashboard, and Mobile APK Host.
 */
const { startServer } = require('../src/api/server');

startServer(Number(process.env.PORT || 3000), '0.0.0.0').catch((err) => {
  console.error('[OcuScan Launcher] Error:', err);
  process.exit(1);
});
