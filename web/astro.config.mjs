import { defineConfig } from 'astro/config';

const siteUrl = process.env.SITE_URL || 'https://news-deframe.august0422.com';

export default defineConfig({
  site: siteUrl,
  output: 'static',
  trailingSlash: 'ignore',
});
