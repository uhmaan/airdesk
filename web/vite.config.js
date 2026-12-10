import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // 127.0.0.1 (not localhost) and a fixed port, matching the API's CORS_ORIGINS.
  server: { host: '127.0.0.1', port: 5173, strictPort: true },
})
