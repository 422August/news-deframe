import type { EventPreview } from '../lib/events';

const isEn = document.documentElement.lang.toLowerCase().startsWith('en');

type PreviewMap = Record<string, EventPreview>;

function createDrawerElement(data: EventPreview | undefined, href: string): HTMLDivElement {
  const drawer = document.createElement('div');
  drawer.className = 'event-row-drawer';

  if (!data) {
    const p = document.createElement('p');
    p.className = 'small-muted';
    p.style.margin = '0';
    p.textContent = isEn
      ? 'No summary available. Click the headline to view the full comparison.'
      : '無摘要資料，請點擊標題閱讀完整版面。';
    drawer.appendChild(p);
    return drawer;
  }

  if (data.s) {
    const sum = document.createElement('p');
    sum.className = 'event-summary';
    sum.textContent = data.s;
    drawer.appendChild(sum);
  }

  if (data.h.length > 0) {
    const ul = document.createElement('ul');
    ul.className = 'highlights-list';
    for (const hl of data.h) {
      const li = document.createElement('li');
      li.textContent = hl;
      ul.appendChild(li);
    }
    drawer.appendChild(ul);
  }

  if (data.c.length > 0) {
    const cl = document.createElement('div');
    cl.className = 'small-muted';
    cl.style.marginBottom = '6px';
    const strong = document.createElement('strong');
    strong.textContent = isEn ? 'Framing Clusters: ' : '框架分群：';
    cl.appendChild(strong);
    cl.appendChild(
      document.createTextNode(
        isEn
          ? data.c.map((fc) => `Cluster ${fc.id} (${fc.src.join(', ')})`).join(' / ')
          : data.c.map((fc) => `群組 ${fc.id}（${fc.src.join('、')}）`).join(' ／ ')
      )
    );
    drawer.appendChild(cl);
  }

  if (data.a.length > 0) {
    const pl = document.createElement('div');
    pl.className = 'preview-list';
    for (const art of data.a) {
      const item = document.createElement('div');
      item.className = 'preview-item';
      const s = document.createElement('strong');
      s.textContent = art.src;
      const t = document.createElement('span');
      t.textContent = art.t;
      item.appendChild(s);
      item.appendChild(t);
      pl.appendChild(item);
    }
    drawer.appendChild(pl);
  }

  const footer = document.createElement('div');
  footer.className = 'row-footer';

  const tags = document.createElement('div');
  tags.className = 'entity-tags';
  for (const ent of data.e) {
    const span = document.createElement('span');
    span.textContent = `#${ent}`;
    tags.appendChild(span);
  }
  footer.appendChild(tags);

  if (href) {
    const link = document.createElement('a');
    link.href = href;
    link.className = 'btn-link';
    link.textContent = isEn ? 'Read Full Comparison →' : '翻閱完整對照版 →';
    footer.appendChild(link);
  }

  drawer.appendChild(footer);
  return drawer;
}

function initWireList(): void {
  const list = document.querySelector<HTMLElement>('[data-wire-list]');
  if (!list) return;

  const previewEndpoint = list.getAttribute('data-preview-url') || '';
  const rows = Array.from(list.querySelectorAll<HTMLElement>('.event-row'));
  const frontPageSection = document.getElementById('frontpage-section');
  const searchInput = document.getElementById('event-search') as HTMLInputElement | null;
  const outletSelect = document.getElementById('outlet-filter') as HTMLSelectElement | null;
  const outletVsSelect = document.getElementById('outlet-filter-vs') as HTMLSelectElement | null;
  const entitySelect = document.getElementById('entity-filter') as HTMLSelectElement | null;
  const dateJump = document.getElementById('date-jump') as HTMLSelectElement | null;
  const resetBtn = document.getElementById('reset-filters-btn') as HTMLButtonElement | null;
  const hotBtn = document.getElementById('filter-hot-btn') as HTMLButtonElement | null;
  const toggleBtn = document.getElementById('toggle-all-events') as HTMLButtonElement | null;
  const showAllBtn = document.getElementById('show-all-events') as HTMLButtonElement | null;
  const countStatus = document.getElementById('wire-count-status');

  let hotOnly = false;
  let showingAll = false;
  let previewCache: PreviewMap | null = null;
  let previewPromise: Promise<PreviewMap> | null = null;

  function loadPreviews(): Promise<PreviewMap> {
    if (previewCache) return Promise.resolve(previewCache);
    if (!previewEndpoint) return Promise.resolve({});
    if (!previewPromise) {
      previewPromise = fetch(previewEndpoint)
        .then((res) => (res.ok ? (res.json() as Promise<PreviewMap>) : {}))
        .then((data) => {
          previewCache = data || {};
          return previewCache;
        })
        .catch(() => ({}));
    }
    return previewPromise;
  }

  function syncToggleAllBtn(): void {
    if (!toggleBtn) return;
    const visible = rows.filter((row) => !row.hidden);
    const anyClosed = visible.some((row) => {
      const btn = row.querySelector<HTMLButtonElement>('.expand-row-btn');
      return Boolean(btn && btn.getAttribute('aria-expanded') !== 'true');
    });
    const allOpen = visible.length > 0 && !anyClosed;
    toggleBtn.textContent = isEn
      ? allOpen
        ? 'Collapse All'
        : 'Expand All'
      : allOpen
        ? '全部收合'
        : '全部展開';
    toggleBtn.setAttribute('aria-pressed', allOpen ? 'true' : 'false');
  }

  async function setRowExpanded(row: HTMLElement, expanded: boolean): Promise<void> {
    const btn = row.querySelector<HTMLButtonElement>('.expand-row-btn');
    if (!btn) return;
    let drawer = row.querySelector<HTMLElement>('.event-row-drawer');

    if (expanded) {
      btn.disabled = true;
      if (!drawer) {
        btn.textContent = isEn ? 'Loading…' : '載入中…';
        const slug = row.dataset.slug || '';
        const href = row.querySelector<HTMLAnchorElement>('.event-row-link')?.getAttribute('href') || '';
        const map = await loadPreviews();
        drawer = row.querySelector<HTMLElement>('.event-row-drawer');
        if (!drawer) {
          drawer = createDrawerElement(map[slug], href);
          row.appendChild(drawer);
        }
      }
      drawer.hidden = false;
      btn.disabled = false;
      btn.setAttribute('aria-expanded', 'true');
      btn.textContent = isEn ? 'Collapse' : '收合';
    } else {
      if (drawer) drawer.hidden = true;
      btn.setAttribute('aria-expanded', 'false');
      btn.textContent = isEn ? 'Expand' : '展開';
    }
    syncToggleAllBtn();
  }

  for (const row of rows) {
    const btn = row.querySelector<HTMLButtonElement>('.expand-row-btn');
    if (!btn) continue;
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const isOpen = btn.getAttribute('aria-expanded') === 'true';
      void setRowExpanded(row, !isOpen);
    });
  }

  function applyFilters(): void {
    const q = (searchInput?.value || '').trim().toLowerCase();
    const outletA = (outletSelect?.value || '').trim();
    const outletB = (outletVsSelect?.value || '').trim();
    const entity = (entitySelect?.value || '').trim();
    const filtering = Boolean(q) || Boolean(outletA) || Boolean(outletB) || Boolean(entity) || hotOnly;

    if (frontPageSection) {
      frontPageSection.hidden = filtering;
    }

    let visibleCount = 0;
    for (const row of rows) {
      const isFrontLeadOnly = row.dataset.frontpage === 'true';
      const count = Number(row.dataset.sourceCount || '0');
      const text = row.dataset.search || '';
      const sourcesList = (row.dataset.sources || '').split('\n');
      const entitiesList = (row.dataset.entities || '').split('\n');
      const matchHot = !hotOnly || count >= 5;
      const matchOutletA = !outletA || sourcesList.includes(outletA);
      const matchOutletB = !outletB || sourcesList.includes(outletB);
      const matchEntity = !entity || entitiesList.includes(entity);
      const matchQuery = !q || text.includes(q);
      const matchLeadPlacement = filtering || !isFrontLeadOnly;
      const matchLimit = filtering || showingAll || row.dataset.initialHidden !== 'true';
      const visible =
        matchHot && matchOutletA && matchOutletB && matchEntity && matchQuery && matchLeadPlacement && matchLimit;
      row.hidden = !visible;
      if (visible) visibleCount += 1;
    }

    if (showAllBtn) {
      showAllBtn.hidden = filtering || showingAll;
    }
    if (resetBtn) {
      resetBtn.hidden = !filtering;
    }
    if (countStatus) {
      if (!filtering) {
        countStatus.textContent = '';
      } else if (outletA && outletB) {
        countStatus.textContent = isEn
          ? `${outletA} × ${outletB}: ${visibleCount} shared events`
          : `${outletA} × ${outletB} 同時報導：${visibleCount} 則事件`;
      } else {
        countStatus.textContent = isEn
          ? `Matching events: ${visibleCount}`
          : `符合條件：${visibleCount} 則新聞`;
      }
    }
  }

  if (searchInput) {
    searchInput.addEventListener('input', applyFilters);
    searchInput.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && searchInput.value) {
        searchInput.value = '';
        applyFilters();
      }
    });
  }

  if (outletSelect) outletSelect.addEventListener('change', applyFilters);
  if (outletVsSelect) outletVsSelect.addEventListener('change', applyFilters);
  if (entitySelect) entitySelect.addEventListener('change', applyFilters);
  if (dateJump) {
    dateJump.addEventListener('change', () => {
      if (dateJump.value) {
        window.location.href = dateJump.value;
      }
    });
  }

  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      if (searchInput) searchInput.value = '';
      if (outletSelect) outletSelect.value = '';
      if (outletVsSelect) outletVsSelect.value = '';
      if (entitySelect) entitySelect.value = '';
      hotOnly = false;
      if (hotBtn) {
        hotBtn.classList.remove('active');
        hotBtn.setAttribute('aria-pressed', 'false');
      }
      applyFilters();
    });
  }

  if (hotBtn) {
    hotBtn.addEventListener('click', () => {
      hotOnly = !hotOnly;
      hotBtn.classList.toggle('active', hotOnly);
      hotBtn.setAttribute('aria-pressed', hotOnly ? 'true' : 'false');
      applyFilters();
    });
  }

  if (showAllBtn) {
    showAllBtn.addEventListener('click', () => {
      showingAll = true;
      applyFilters();
    });
  }

  if (toggleBtn) {
    toggleBtn.addEventListener('click', async () => {
      const visible = rows.filter((row) => !row.hidden);
      const anyClosed = visible.some((row) => {
        const btn = row.querySelector<HTMLButtonElement>('.expand-row-btn');
        return Boolean(btn && btn.getAttribute('aria-expanded') !== 'true');
      });
      if (anyClosed) {
        await loadPreviews();
      }
      await Promise.all(visible.map((row) => setRowExpanded(row, anyClosed)));
      syncToggleAllBtn();
    });
  }
}

initWireList();
