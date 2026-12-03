import type { APIRoute } from 'astro';
import { getEntityProfiles } from '../../lib/events';
import { buildEntitiesCsv } from '../../lib/openData';

export const GET: APIRoute = ({ site }) => {
  const baseUrl = (site?.toString() || 'https://news-deframe.august0422.com').replace(/\/$/, '');
  const csv = buildEntitiesCsv(getEntityProfiles(2, 150), baseUrl);

  return new Response(csv, {
    headers: {
      'Content-Type': 'text/csv; charset=utf-8',
      'Content-Disposition': 'attachment; filename="news-deframe-entities.csv"',
    },
  });
};
