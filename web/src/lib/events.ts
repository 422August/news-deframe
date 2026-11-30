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
  return readJsonSafe(LATEST_FILE) ?? EMPTY_SNAPSHOT;
}

export function getAllArchiveDates(): string[] {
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
  return Array.from(dates).sort((a, b) => b.localeCompare(a));
}

export function getSnapshotByDate(date: string): EventsSnapshot | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) return null;
  return readJsonSafe(path.join(ARCHIVE_DIR, `${date}.json`));
}

export function getAllEvents(): StructuredEventResult[] {
  const bySlug = new Map<string, StructuredEventResult>();

  // Load archive files oldest-first so latest snapshot overwrites duplicates
  const datesAsc = getAllArchiveDates().reverse();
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

  return Array.from(bySlug.values()).sort((a, b) => {
    const dateDiff = b.date.localeCompare(a.date);
    if (dateDiff !== 0) return dateDiff;
    return b.source_count - a.source_count;
  });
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
