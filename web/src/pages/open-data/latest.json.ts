import type { APIRoute } from 'astro';
import { getLatestSnapshot } from '../../lib/events';
import { distillEventForOpenData, OPEN_DATA_LICENSE } from '../../lib/openData';

export const GET: APIRoute = () => {
  const snapshot = getLatestSnapshot();
  const events = (snapshot.events ?? []).map(distillEventForOpenData);

  return new Response(
    JSON.stringify(
      {
        license: OPEN_DATA_LICENSE,
        date: snapshot.date,
        generated_at: snapshot.generated_at,
        event_count: events.length,
        events,
      },
      null,
      2
    ),
    {
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'Content-Disposition': 'attachment; filename="news-deframe-latest.json"',
      },
    }
  );
};
