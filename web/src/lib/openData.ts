import { DEFAULT_SITE_URL, isEn } from './site';
import type { EntityProfile } from './events';
import type { StructuredEventResult } from './types';

export const OPEN_DATA_LICENSE = isEn
  ? {
      id: 'CC BY-NC-ND 4.0',
      name: 'Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International',
      shortNote:
        'Allows non-commercial redistribution and research citation with attribution; no derivatives or commercial use.',
      url: 'https://creativecommons.org/licenses/by-nc-nd/4.0/',
      attribution: `news-deframe / August0422 (${DEFAULT_SITE_URL})`,
      copyrightNotice:
        'Structured metrics, event clusters, and cross-outlet statistics in this dataset are released under CC BY-NC-ND 4.0. Copyright of original headlines and article links belongs to their respective news publishers; no full article bodies are reproduced.',
    }
  : {
      id: 'CC BY-NC-ND 4.0',
      name: '創用 CC 姓名標示－非商業性－禁止改作 4.0 國際授權條款',
      shortNote: '允許非商業性質之完整轉載與研究引用，須標示出處，禁止改作或衍生商業用途。',
      url: 'https://creativecommons.org/licenses/by-nc-nd/4.0/deed.zh-hant',
      attribution: '新聞解構工具（news-deframe） / August0422（https://news-deframe.august0422.com）',
      copyrightNotice:
        '本資料集之結構化指標、事件分群與跨媒體統計資料採 CC BY-NC-ND 4.0 釋出；原始新聞標題與連結之著作權均歸原新聞媒體所有，資料集不重製原文內文。',
    };

export interface DistilledOpenDataEvent {
  event_id: string;
  slug: string;
  date: string;
  updated_at: string;
  headline: string;
  source_count: number;
  article_count: number;
  sources: string[];
  key_entities: string[];
  metrics: {
    shared_claim_count: number;
    single_outlet_claim_count: number;
    entity_count: number;
    framing_cluster_count: number;
  };
  framing_clusters: Array<{
    cluster_id: number;
    sources: string[];
  }>;
  article_links: Array<{
    source: string;
    title: string;
    url: string;
    published_at: string;
    framing_cluster_id: number | null;
  }>;
}

export function distillEventForOpenData(ev: StructuredEventResult): DistilledOpenDataEvent {
  return {
    event_id: ev.event_id,
    slug: ev.slug,
    date: ev.date,
    updated_at: ev.updated_at,
    headline: ev.headline,
    source_count: ev.source_count,
    article_count: ev.article_count,
    sources: ev.sources,
    key_entities: ev.key_entities,
    metrics: {
      shared_claim_count: ev.metrics.shared_claim_count,
      single_outlet_claim_count: ev.metrics.single_outlet_claim_count,
      entity_count: ev.metrics.entity_count,
      framing_cluster_count: ev.metrics.framing_cluster_count,
    },
    framing_clusters: (ev.framing_clusters ?? []).map((fc) => ({
      cluster_id: fc.cluster_id,
      sources: fc.sources,
    })),
    article_links: (ev.articles ?? []).map((art) => ({
      source: art.source,
      title: art.title,
      url: art.url,
      published_at: art.published_at,
      framing_cluster_id: art.framing_cluster_id,
    })),
  };
}

function escapeCsvCell(value: unknown): string {
  const s = value === null || value === undefined ? '' : String(value);
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function toCsvWithBom(headers: string[], rows: unknown[][]): string {
  const lines = [
    headers.map(escapeCsvCell).join(','),
    ...rows.map((row) => row.map(escapeCsvCell).join(',')),
  ];
  return `\uFEFF${lines.join('\r\n')}\r\n`;
}

export function buildEventsCsv(events: StructuredEventResult[], baseUrl: string): string {
  const headers = [
    'date',
    'updated_at',
    'event_id',
    'slug',
    'headline',
    'source_count',
    'article_count',
    'sources',
    'key_entities',
    'shared_claim_count',
    'single_outlet_claim_count',
    'framing_cluster_count',
    'page_url',
  ];
  const rows = events.map((ev) => [
    ev.date,
    ev.updated_at,
    ev.event_id,
    ev.slug,
    ev.headline,
    ev.source_count,
    ev.article_count,
    (ev.sources ?? []).join('; '),
    (ev.key_entities ?? []).join('; '),
    ev.metrics?.shared_claim_count ?? 0,
    ev.metrics?.single_outlet_claim_count ?? 0,
    ev.metrics?.framing_cluster_count ?? 0,
    `${baseUrl}/event/${encodeURIComponent(ev.slug)}`,
  ]);
  return toCsvWithBom(headers, rows);
}

export function buildEntitiesCsv(profiles: EntityProfile[], baseUrl: string): string {
  const headers = [
    'entity',
    'event_count',
    'total_outlet_mentions',
    'latest_date',
    'top_outlets',
    'page_url',
  ];
  const rows = profiles.map((ep) => [
    ep.name,
    ep.eventCount,
    ep.totalOutletMentions,
    ep.latestDate,
    ep.outletUsage
      .slice(0, 5)
      .map((u) => `${u.source}(${u.appearances})`)
      .join('; '),
    `${baseUrl}/entity/${encodeURIComponent(ep.name)}`,
  ]);
  return toCsvWithBom(headers, rows);
}
