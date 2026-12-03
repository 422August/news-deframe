import type { APIRoute } from 'astro';
import { getAllArchiveDates, getAllEvents } from '../../lib/events';
import { distillEventForOpenData, OPEN_DATA_LICENSE } from '../../lib/openData';

export const GET: APIRoute = () => {
  const dates = getAllArchiveDates();
  const events = getAllEvents().map(distillEventForOpenData);

  return new Response(
    JSON.stringify(
      {
        license: OPEN_DATA_LICENSE,
        available_dates: dates,
        event_count: events.length,
        events,
      },
      null,
      2
    ),
    {
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'Content-Disposition': 'attachment; filename="news-deframe-all-events.json"',
      },
    }
  );
};
