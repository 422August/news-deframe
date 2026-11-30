import { defineConfig } from 'astro/config';

const siteUrl = process.env.SITE_URL || 'https://august0422.com';

export default defineConfig({
  site: siteUrl,
  output: 'static',
  trailingSlash: 'ignore',
});
