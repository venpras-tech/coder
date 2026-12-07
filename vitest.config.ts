import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    exclude: [
      "**/node_modules/**",
      "**/dist/**",
      "**/target/**",
      "backups/**",
      "**/_backup/**",
    ],
  },
});
