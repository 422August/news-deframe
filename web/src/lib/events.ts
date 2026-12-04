import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { isEn, MAX_INDEXED_ENTITIES, MIN_ENTITY_EVENTS } from './site';
import type { EventsSnapshot, StructuredEventResult } from './types';

const DEFAULT_DATA_REL = isEn ? '../../../data/en' : '../../../data';
const DATA_DIR = process.env.DATA_DIR
  ? path.resolve(process.env.DATA_DIR)
  : fileURLToPath(new URL(DEFAULT_DATA_REL, import.meta.url));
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
    if (/^\d{4}-\d{2}-\d{2}$/.test(d) && fs.existsSync(path.join(ARCHIVE_DIR, `${d}.json`))) {
      dates.add(d);
    }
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

export interface EntityOutletUsage {
  source: string;
  appearances: number;
  topVerbs: Array<{ word: string; count: number }>;
  topModifiers: Array<{ word: string; count: number }>;
}

export interface EntityProfile {
  name: string;
  eventCount: number;
  totalOutletMentions: number;
  latestDate: string;
  events: StructuredEventResult[];
  outletUsage: EntityOutletUsage[];
}

let cachedAllEntities: EntityProfile[] | null = null;

function buildAllEntityProfiles(): EntityProfile[] {
  if (cachedAllEntities) return cachedAllEntities;
  const allEvents = getAllEvents();

  interface Acc {
    events: StructuredEventResult[];
    totalOutletMentions: number;
    byOutlet: Map<
      string,
      {
        appearances: number;
        verbs: Map<string, number>;
        modifiers: Map<string, number>;
      }
    >;
  }

  const map = new Map<string, Acc>();
  const ensure = (rawName: string): Acc | null => {
    const name = rawName.trim();
    if (name.length < 2) return null;
    let entry = map.get(name);
    if (!entry) {
      entry = { events: [], totalOutletMentions: 0, byOutlet: new Map() };
      map.set(name, entry);
    }
    return entry;
  };

  for (const ev of allEvents) {
    const seenInEvent = new Set<string>();
    for (const ent of ev.key_entities ?? []) {
      const name = ent.trim();
      if (name.length < 2 || seenInEvent.has(name)) continue;
      const acc = ensure(name);
      if (!acc) continue;
      seenInEvent.add(name);
      acc.events.push(ev);
      acc.totalOutletMentions += ev.source_count ?? ev.sources.length;
    }

    for (const af of ev.actor_framing ?? []) {
      const acc = ensure(af.entity_name);
      if (!acc) continue;
      if (!seenInEvent.has(af.entity_name.trim())) {
        seenInEvent.add(af.entity_name.trim());
        acc.events.push(ev);
        acc.totalOutletMentions += ev.source_count ?? ev.sources.length;
      }
      for (const out of af.outlets ?? []) {
        let outStat = acc.byOutlet.get(out.source);
        if (!outStat) {
          outStat = { appearances: 0, verbs: new Map(), modifiers: new Map() };
          acc.byOutlet.set(out.source, outStat);
        }
        outStat.appearances += 1;
        for (const v of out.associated_verbs ?? []) {
          if (v) outStat.verbs.set(v, (outStat.verbs.get(v) ?? 0) + 1);
        }
        for (const m of out.modifiers ?? []) {
          if (m) outStat.modifiers.set(m, (outStat.modifiers.get(m) ?? 0) + 1);
        }
      }
    }

    for (const wd of ev.wording_differences ?? []) {
      const acc = map.get(wd.target.trim());
      if (!acc) continue;
      for (const [source, words] of Object.entries(wd.by_outlet ?? {})) {
        let outStat = acc.byOutlet.get(source);
        if (!outStat) {
          outStat = { appearances: 0, verbs: new Map(), modifiers: new Map() };
          acc.byOutlet.set(source, outStat);
        }
        for (const w of words ?? []) {
          if (w) outStat.modifiers.set(w, (outStat.modifiers.get(w) ?? 0) + 1);
        }
      }
    }
  }

  const sortWordCounts = (m: Map<string, number>) =>
    Array.from(m.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0], 'zh-Hant'))
      .slice(0, 8)
      .map(([word, count]) => ({ word, count }));

  cachedAllEntities = Array.from(map.entries())
    .map(([name, acc]) => ({
      name,
      eventCount: acc.events.length,
      totalOutletMentions: acc.totalOutletMentions,
      latestDate: acc.events[0]?.date ?? '',
      events: acc.events,
      outletUsage: Array.from(acc.byOutlet.entries())
        .map(([source, st]) => ({
          source,
          appearances: st.appearances,
          topVerbs: sortWordCounts(st.verbs),
          topModifiers: sortWordCounts(st.modifiers),
        }))
        .sort((a, b) => b.appearances - a.appearances || a.source.localeCompare(b.source, 'zh-Hant')),
    }))
    .sort(
      (a, b) =>
        b.eventCount - a.eventCount ||
        b.totalOutletMentions - a.totalOutletMentions ||
        a.name.localeCompare(b.name, 'zh-Hant')
    );

  return cachedAllEntities;
}

let cachedIndexedEntityNames: Set<string> | null = null;

export function getEntityProfiles(
  minEvents = MIN_ENTITY_EVENTS,
  maxEntities = MAX_INDEXED_ENTITIES
): EntityProfile[] {
  return buildAllEntityProfiles()
    .filter((ep) => ep.eventCount >= minEvents)
    .slice(0, maxEntities);
}

export function getIndexedEntityNames(
  minEvents = MIN_ENTITY_EVENTS,
  maxEntities = MAX_INDEXED_ENTITIES
): Set<string> {
  if (minEvents === MIN_ENTITY_EVENTS && maxEntities === MAX_INDEXED_ENTITIES) {
    if (!cachedIndexedEntityNames) {
      cachedIndexedEntityNames = new Set(getEntityProfiles(minEvents, maxEntities).map((ep) => ep.name));
    }
    return cachedIndexedEntityNames;
  }
  return new Set(getEntityProfiles(minEvents, maxEntities).map((ep) => ep.name));
}

export function entityHref(name: string): string {
  return `/entity/${encodeURIComponent(name)}`;
}

export function eventHref(slug: string): string {
  return `/event/${encodeURIComponent(slug)}`;
}

export function formatTaipeiTime(iso: string): string {
  if (!iso) return isEn ? 'Not yet updated' : '尚未更新';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  if (isEn) {
    return (
      new Intl.DateTimeFormat('en-US', {
        timeZone: 'UTC',
        year: 'numeric',
        month: 'short',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
        hour12: false,
      }).format(d) + ' UTC'
    );
  }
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
  if (isEn) {
    switch (category) {
      case 'Widely shared':
        return 'Widely shared';
      case 'Commonly reported':
        return 'Majority coverage';
      case 'Minority coverage':
        return 'Minority coverage';
      case 'Single-outlet':
      case 'Rare claim':
        return 'Single-outlet';
      default:
        return category;
    }
  }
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
  if (isEn) {
    switch (targetType) {
      case 'EVENT_NOUN':
        return 'Event Noun';
      case 'VERB_ACTION':
        return 'Action Modifier';
      case 'ACTOR_VERB':
        return 'Action Verb';
      case 'PERSON':
      case 'PER':
        return 'Person';
      case 'ORG':
        return 'Organization';
      case 'GPE':
      case 'LOC':
        return 'Location';
      case 'NORP':
        return 'Group';
      case 'EVENT':
        return 'Event';
      default:
        return targetType;
    }
  }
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
