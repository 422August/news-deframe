const rawLang = (
  process.env.SITE_LANG ??
  import.meta.env.SITE_LANG ??
  process.env.PUBLIC_SITE_LANG ??
  import.meta.env.PUBLIC_SITE_LANG ??
  ''
)
  .trim()
  .toLowerCase();
export const SITE_LANG: 'zh' | 'en' = rawLang === 'en' ? 'en' : 'zh';
export const isEn = SITE_LANG === 'en';
export const DEFAULT_SITE_URL = isEn
  ? 'https://en.news-deframe.august0422.com'
  : 'https://news-deframe.august0422.com';
export const MIN_ENTITY_EVENTS = 2;
export const MAX_INDEXED_ENTITIES = 150;

export function getSiteUrl(site?: URL | string | null): string {
  return (site?.toString() || DEFAULT_SITE_URL).replace(/\/$/, '');
}

/**
 * Serialize JSON for embedding inside HTML <script> tags without allowing </script> breakout.
 */
export function safeJsonForHtml(data: unknown): string {
  return JSON.stringify(data)
    .replace(/</g, '\\u003c')
    .replace(/>/g, '\\u003e')
    .replace(/&/g, '\\u0026');
}

/**
 * Validate external URLs to allow only http: and https: schemes.
 */
export function safeExternalUrl(url: string | undefined | null): string | undefined {
  if (!url) return undefined;
  try {
    const parsed = new URL(url.trim());
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.toString();
    }
  } catch {
    // Invalid URL
  }
  return undefined;
}

export function escapeXml(str: string): string {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}
