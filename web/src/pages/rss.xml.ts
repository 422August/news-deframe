import type { APIRoute } from 'astro';
import {
  eventHref,
  filterVisibleHighlights,
  getAllEvents,
  getLatestSnapshot,
} from '../lib/events';
import { escapeXml, getSiteUrl, isEn } from '../lib/site';

function toRfc822(isoOrDate: string): string {
  const parsed = new Date(isoOrDate);
  if (Number.isNaN(parsed.getTime())) {
    return new Date().toUTCString();
  }
  return parsed.toUTCString();
}

export const GET: APIRoute = ({ site }) => {
  const baseUrl = getSiteUrl(site);
  const latest = getLatestSnapshot();
  const events = getAllEvents().slice(0, 30);

  const lastBuildDate = toRfc822(latest.generated_at || latest.date || new Date().toISOString());

  const itemsXml = events
    .map((ev) => {
      const link = `${baseUrl}${eventHref(ev.slug)}`;
      const pubDate = toRfc822(ev.updated_at || `${ev.date}T08:00:00+08:00`);
      const filteredHighlights = filterVisibleHighlights(ev.highlights);
      const highlightsText =
        filteredHighlights.length > 0
          ? isEn
            ? ` | Framing highlights: ${filteredHighlights.join(' ')}`
            : `｜結構差異重點：${filteredHighlights.join(' ')}`
          : '';
      const description = isEn
        ? `${ev.neutral_summary} (Outlets compared: ${ev.sources.join(', ')})${highlightsText}`
        : `${ev.neutral_summary}（對照媒體：${ev.sources.join('、')}）${highlightsText}`;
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

  const rssTitle = isEn
    ? 'news-deframe · English Edition'
    : '新聞解構工具 · news-deframe';
  const rssDesc = isEn
    ? 'Automated structural comparison of how international English-language news outlets frame the same world politics, economy, and society events.'
    : '每日自動追蹤台灣多家主要媒體對同一熱門新聞事件的報導，拆解用詞差異、關鍵動詞與事實陳述覆蓋對照。';
  const rssLang = isEn ? 'en-US' : 'zh-Hant-TW';

  const rssXml = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>${escapeXml(rssTitle)}</title>
    <link>${escapeXml(`${baseUrl}/`)}</link>
    <description>${escapeXml(rssDesc)}</description>
    <language>${rssLang}</language>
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
