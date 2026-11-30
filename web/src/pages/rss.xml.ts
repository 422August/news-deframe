import type { APIRoute } from 'astro';
import {
  eventHref,
  getAllEvents,
  getLatestSnapshot,
} from '../lib/events';

function escapeXml(value: string): string {
  return (value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function toRfc822(isoOrDate: string): string {
  const parsed = new Date(isoOrDate);
  if (Number.isNaN(parsed.getTime())) {
    return new Date().toUTCString();
  }
  return parsed.toUTCString();
}

export const GET: APIRoute = ({ site }) => {
  const baseUrl = (site?.toString() || 'https://news-deframe.august0422.com').replace(/\/$/, '');
  const latest = getLatestSnapshot();
  const events = getAllEvents().slice(0, 30);

  const lastBuildDate = toRfc822(latest.generated_at || latest.date || new Date().toISOString());

  const itemsXml = events
    .map((ev) => {
      const link = `${baseUrl}${eventHref(ev.slug)}`;
      const pubDate = toRfc822(ev.updated_at || `${ev.date}T08:00:00+08:00`);
      const filteredHighlights = (ev.highlights ?? []).filter(
        (hl) => !hl.includes('被動語態') && !hl.includes('主體性呈現')
      );
      const highlightsText =
        filteredHighlights.length > 0
          ? `｜結構差異重點：${filteredHighlights.join(' ')}`
          : '';
      const description = `${ev.neutral_summary}（對照媒體：${ev.sources.join('、')}）${highlightsText}`;
      const categories = ev.key_entities
        .slice(0, 5)
        .map((ent) => `      <category>${escapeXml(ent)}</category>`)
        .join('\n');

      return `    <item>
      <title>${escapeXml(ev.headline)}</title>
      <link>${escapeXml(link)}</link>
      <guid isPermaLink="true">${escapeXml(link)}</guid>
      <pubDate>${escapeXml(pubDate)}</pubDate>
      <description>${escapeXml(description)}</description>
${categories}
    </item>`;
    })
    .join('\n');

  const rssXml = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>台灣新聞立場對照與去框觀測站 · news-deframe</title>
    <link>${escapeXml(`${baseUrl}/`)}</link>
    <description>每日自動追蹤台灣多家主要媒體對同一熱門新聞事件的報導，拆解用詞差異、關鍵動詞與事實陳述覆蓋對照。</description>
    <language>zh-Hant-TW</language>
    <lastBuildDate>${escapeXml(lastBuildDate)}</lastBuildDate>
    <atom:link href="${escapeXml(`${baseUrl}/rss.xml`)}" rel="self" type="application/rss+xml" />
${itemsXml}
  </channel>
</rss>
`;

  return new Response(rssXml, {
    headers: {
      'Content-Type': 'application/xml; charset=utf-8',
    },
  });
};
