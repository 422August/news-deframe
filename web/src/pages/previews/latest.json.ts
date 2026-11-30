import type { APIRoute } from 'astro';
import { buildPreviewMap, getLatestSnapshot } from '../../lib/events';

export const GET: APIRoute = () => {
  const snapshot = getLatestSnapshot();
  return new Response(JSON.stringify(buildPreviewMap(snapshot.events ?? [])), {
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'public, max-age=300',
    },
  });
};
