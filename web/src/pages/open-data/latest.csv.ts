import type { APIRoute } from 'astro';
import { getLatestSnapshot } from '../../lib/events';
import { buildEventsCsv } from '../../lib/openData';

export const GET: APIRoute = ({ site }) => {
  const baseUrl = (site?.toString() || 'https://news-deframe.august0422.com').replace(/\/$/, '');
  const snapshot = getLatestSnapshot();
  const csv = buildEventsCsv(snapshot.events ?? [], baseUrl);

  return new Response(csv, {
    headers: {
      'Content-Type': 'text/csv; charset=utf-8',
      'Content-Disposition': 'attachment; filename="news-deframe-latest.csv"',
    },
  });
};
