# Local code-only synthetic demo

1. Install Node.js 20+ if needed, open a terminal in this repository, and run `node demo/serve.mjs`.
2. Open the printed `http://127.0.0.1:8788/synthetic-demo/` address. A prominent SYNTHETIC DEMO banner confirms that no trained models run.
3. Click the generated Analyze, Benchmark and Evaluation buttons. For Benchmark click Run 15 passes; for Evaluation click Run Evaluation, then download `synthetic-results.csv`. These are fixed fictional outputs and UI timings, not predictions, real accuracy or device performance.
4. Check the browser has a controlling service worker; stop the server with Ctrl+C and reload on the same origin to inspect the synthetic offline bundle. Resume with the same command. For an automated browser smoke check use Node.js 22+ and `node demo/smoke-test.mjs` (set `EDGE_BROWSER` to your Chromium executable if needed).

No external packages, photos, model files or training datasets are required for the synthetic demo. It starts only a local loopback HTTP server. It serves only explicit first-party files and generated fixtures on loopback. A dedicated `/synthetic-demo/` service-worker scope and cache namespace, plus a separate default port, separate this fixture from the real private model workflow. Keep real and synthetic origins separate. Browser storage eviction may require reinstall.

## Real private model application (optional, not distributed)


1. In a checkout with all authorized web model assets, open PowerShell in `web_app/` (not the repository root).
2. After separately verifying and supplying every model and dependency file, use a DIFFERENT unused loopback port from the synthetic demo:
   ```powershell
   python -m http.server 8766 --bind 127.0.0.1
   ```
3. Open `http://localhost:8766/` in your browser. Wait for `Models loaded (v28)`; confirm the browser supports service workers and the page is controlled before testing offline. A successful model load alone does not establish successful offline installation.
4. Analyze a consenting image; Benchmark measures 15 sequential passes; Evaluate imports your private CSV and matching images. If you want to test offline locally, wait for the worker and stop the server, then reload twice. This is a desktop check, not an iPhone measurement.

## Phone access

An ordinary address such as `http://<LAN_IP>:8766/` can be used online only (if you deliberately bind the server to the private LAN and firewall permits access). It is not a secure context on an iPhone and cannot install the service worker. For offline use over another device, use your own trusted HTTPS origin with a certificate trusted by that device, serve the same complete `web_app/` folder, and verify service-worker control first. The review did not provision HTTPS or test a real phone.

When a new complete release is installed, close all app tabs, then reopen. A failed update should leave the old bundle intact. Web storage eviction or manual site-data deletion can require a fresh online install. The cached model release and app version must be updated together; do not mix asset versions on a deployed origin.

Read [README](README.md) for historical results, limitations and responsible-use constraints. Never upload private photos, model files or course materials merely to test the demo.
