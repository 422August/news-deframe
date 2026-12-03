import type { APIRoute } from 'astro';
import {
  eventHref,
  getAllArchiveDates,
  getAllEvents,
  getLatestSnapshot,
} from '../lib/events';

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

export const GET: APIRoute = ({ site }) => {
  const baseUrl = (site?.toString() || 'https://news-deframe.august0422.com').replace(/\/$/, '');
  const latest = getLatestSnapshot();
  const archiveDates = getAllArchiveDates();
  const events = getAllEvents();

  const urls: Array<{ loc: string; lastmod?: string; changefreq: string; priority: string }> = [
    {
      loc: `${baseUrl}/`,
      lastmod: latest.date || undefined,
      changefreq: 'daily',
      priority: '1.0',
    },
    {
      loc: `${baseUrl}/archive`,
      lastmod: latest.date || undefined,
      changefreq: 'daily',
      priority: '0.8',
    },
    {
      loc: `${baseUrl}/methodology`,
      changefreq: 'monthly',
      priority: '0.6',
    },
    {
      loc: `${baseUrl}/author`,
      changefreq: 'monthly',
      priority: '0.6',
    },
    {
      loc: `${baseUrl}/status`,
      changefreq: 'daily',
      priority: '0.6',
    },
    {
      loc: `${baseUrl}/tool`,
      changefreq: 'monthly',
      priority: '0.6',
    },
  ];

  for (const d of archiveDates) {
    urls.push({
      loc: `${baseUrl}/archive/${d}`,
      lastmod: d,
      changefreq: 'daily',
      priority: '0.7',
    });
  }

  for (const ev of events) {
    urls.push({
      loc: `${baseUrl}${eventHref(ev.slug)}`,
      lastmod: ev.date,
      changefreq: 'weekly',
      priority: '0.8',
    });
  }

  const body = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls
  .map(
    (u) => `  <url>
    <loc>${escapeXml(u.loc)}</loc>${u.lastmod ? `\n    <lastmod>${escapeXml(u.lastmod)}</lastmod>` : ''}
    <changefreq>${u.changefreq}</changefreq>
    <priority>${u.priority}</priority>
  </url>`
  )
  .join('\n')}
</urlset>
`;

  return new Response(body, {
    headers: {
      'Content-Type': 'application/xml; charset=utf-8',
    },
  });
};
