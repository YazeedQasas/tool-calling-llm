import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { '@': path.resolve(__dirname, './src') } },
  // In development, /api goes to the Python backend (python -m src.api).
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
})
