import type { APIRoute } from 'astro';
import { buildPreviewMap, getAllArchiveDates, getSnapshotByDate } from '../../lib/events';

export function getStaticPaths() {
  return getAllArchiveDates().map((date) => ({
    params: { date },
  }));
}

export const GET: APIRoute = ({ params }) => {
  const snap = getSnapshotByDate(params.date ?? '');
  return new Response(JSON.stringify(buildPreviewMap(snap?.events ?? [])), {
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'public, max-age=86400',
    },
  });
};
