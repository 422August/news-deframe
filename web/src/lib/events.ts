import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { EventsSnapshot, StructuredEventResult } from './types';

const DATA_DIR = fileURLToPath(new URL('../../../data', import.meta.url));
const ARCHIVE_DIR = path.join(DATA_DIR, 'archive');
const LATEST_FILE = path.join(DATA_DIR, 'events.json');

const EMPTY_SNAPSHOT: EventsSnapshot = {
  date: new Date().toISOString().slice(0, 10),
  generated_at: '',
  event_count: 0,
  available_dates: [],
  events: [],
};

// Build-time memoization prevents re-parsing large JSON snapshots across all static routes.
let cachedLatest: EventsSnapshot | null = null;
let cachedDates: string[] | null = null;
let cachedAllEvents: StructuredEventResult[] | null = null;
const cachedSnapshotsByDate = new Map<string, EventsSnapshot | null>();

function readJsonSafe(filePath: string): EventsSnapshot | null {
  try {
    if (!fs.existsSync(filePath)) return null;
    const raw = fs.readFileSync(filePath, 'utf-8');
    const parsed = JSON.parse(raw) as EventsSnapshot;
    if (!parsed || !Array.isArray(parsed.events)) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function getLatestSnapshot(): EventsSnapshot {
  if (!cachedLatest) {
    cachedLatest = readJsonSafe(LATEST_FILE) ?? EMPTY_SNAPSHOT;
  }
  return cachedLatest;
}

export function getAllArchiveDates(): string[] {
  if (cachedDates) return cachedDates;
  const dates = new Set<string>();
  const latest = getLatestSnapshot();
  for (const d of latest.available_dates ?? []) {
    if (/^\d{4}-\d{2}-\d{2}$/.test(d)) dates.add(d);
  }
  if (fs.existsSync(ARCHIVE_DIR)) {
    for (const file of fs.readdirSync(ARCHIVE_DIR)) {
      const m = file.match(/^(\d{4}-\d{2}-\d{2})\.json$/);
      if (m) dates.add(m[1]);
    }
  }
  cachedDates = Array.from(dates).sort((a, b) => b.localeCompare(a));
  return cachedDates;
}

export function getSnapshotByDate(date: string): EventsSnapshot | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) return null;
  if (!cachedSnapshotsByDate.has(date)) {
    cachedSnapshotsByDate.set(date, readJsonSafe(path.join(ARCHIVE_DIR, `${date}.json`)));
  }
  return cachedSnapshotsByDate.get(date) ?? null;
}

export function getAllEvents(): StructuredEventResult[] {
  if (cachedAllEvents) return cachedAllEvents;
  const bySlug = new Map<string, StructuredEventResult>();

  // Load archive files oldest-first so latest snapshot overwrites duplicates
  const datesAsc = getAllArchiveDates().slice().reverse();
  for (const date of datesAsc) {
    const snap = getSnapshotByDate(date);
    if (!snap) continue;
    for (const ev of snap.events) {
      if (ev?.slug) bySlug.set(ev.slug, ev);
    }
  }

  const latest = getLatestSnapshot();
  for (const ev of latest.events) {
    if (ev?.slug) bySlug.set(ev.slug, ev);
  }

  cachedAllEvents = Array.from(bySlug.values()).sort((a, b) => {
    const dateDiff = b.date.localeCompare(a.date);
    if (dateDiff !== 0) return dateDiff;
    return b.source_count - a.source_count;
  });
  return cachedAllEvents;
}

export function filterVisibleHighlights(highlights: string[] | undefined): string[] {
  return (highlights ?? []).filter(
    (hl) => !hl.includes('被動語態') && !hl.includes('主體性呈現')
  );
}

export interface EventPreview {
  s: string; // neutral_summary
  h: string[]; // visible highlights
  c: Array<{ id: number; src: string[] }>; // framing clusters
  a: Array<{ src: string; t: string }>; // top 3 article headlines
  e: string[]; // key entities
}

export function buildPreviewMap(events: StructuredEventResult[]): Record<string, EventPreview> {
  const out: Record<string, EventPreview> = {};
  for (const ev of events) {
    out[ev.slug] = {
      s: ev.neutral_summary,
      h: filterVisibleHighlights(ev.highlights),
      c: (ev.framing_clusters ?? []).map((fc) => ({
        id: fc.cluster_id,
        src: fc.sources,
      })),
      a: (ev.articles ?? []).slice(0, 3).map((art) => ({
        src: art.source,
        t: art.title,
      })),
      e: (ev.key_entities ?? []).slice(0, 5),
    };
  }
  return out;
}

export interface ClusterSegment {
  id: number;
  sources: string[];
  pct: number;
  segClass: string;
}

export function getClusterSegments(ev: StructuredEventResult): ClusterSegment[] {
  const clusters = ev.framing_clusters ?? [];
  if (clusters.length === 0) return [];
  const total = clusters.reduce((acc, c) => acc + Math.max(1, c.sources.length), 0) || 1;
  return clusters.map((fc, idx) => ({
    id: fc.cluster_id,
    sources: fc.sources,
    pct: Math.max(6, Math.round((Math.max(1, fc.sources.length) / total) * 100)),
    segClass: `seg-${Math.min(idx, 4)}`,
  }));
}

export function eventHref(slug: string): string {
  return `/event/${encodeURIComponent(slug)}`;
}

export function formatTaipeiTime(iso: string): string {
  if (!iso) return '尚未更新';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return new Intl.DateTimeFormat('zh-TW', {
    timeZone: 'Asia/Taipei',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).format(d);
}

export function percent(value: number): string {
  return `${Math.round((value ?? 0) * 100)}%`;
}

export function coverageLabelZh(category: string): string {
  switch (category) {
    case 'Widely shared':
      return '多數共同報導';
    case 'Commonly reported':
      return '過半媒體報導';
    case 'Minority coverage':
      return '少數媒體報導';
    case 'Single-outlet':
    case 'Rare claim':
      return '單一媒體獨有';
    default:
      return category;
  }
}

export function targetTypeLabelZh(targetType: string): string {
  switch (targetType) {
    case 'EVENT_NOUN':
      return '事件名詞';
    case 'VERB_ACTION':
      return '動作修飾';
    case 'ACTOR_VERB':
      return '行動動詞';
    case 'PERSON':
    case 'PER':
      return '人物';
    case 'ORG':
      return '機構';
    case 'GPE':
    case 'LOC':
      return '地點';
    case 'NORP':
      return '群體';
    case 'EVENT':
      return '事件';
    default:
      return targetType;
  }
}
