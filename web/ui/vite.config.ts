import { execSync } from 'node:child_process'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'
import pkg from './package.json' with { type: 'json' }

// Every build gets its own id: package version + git commit + build time. It is baked into the bundle and written
// to dist/version.json; open tabs compare the two and reload into the new build (src/version.ts).
const sha = (() => { try { return execSync('git rev-parse --short HEAD').toString().trim() } catch { return 'nogit' } })()
const BUILD = `${pkg.version}+${sha}.${new Date().toISOString().replace(/[-:]/g, '').slice(0, 15)}`

const versionFile = (): Plugin => ({
  name: 'version-file',
  apply: 'build',
  generateBundle() {
    this.emitFile({ type: 'asset', fileName: 'version.json', source: JSON.stringify({ version: pkg.version, build: BUILD }) })
  },
})

// Dev: http://127.0.0.1:5173 with /api proxied to the FastAPI server on :8000 (live data only).
// Build: dist/ (emptied first, so no old asset survives), which web/server.py serves at /.
export default defineConfig({
  plugins: [react(), versionFile()],
  define: { __APP_VERSION__: JSON.stringify(pkg.version), __BUILD_ID__: JSON.stringify(BUILD) },
  build: { emptyOutDir: true },
  server: { host: '127.0.0.1', proxy: { '/api': 'http://127.0.0.1:8000' } },
})
