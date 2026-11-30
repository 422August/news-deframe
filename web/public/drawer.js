(() => {
  const list = document.querySelector('[data-wire-list]');
  if (!list) return;

  const previewEndpoint = list.getAttribute('data-preview-url') || '';
  const rows = Array.from(list.querySelectorAll('.event-row'));
  const frontPageSection = document.getElementById('frontpage-section');
  const searchInput = document.getElementById('event-search');
  const hotBtn = document.getElementById('filter-hot-btn');
  const toggleBtn = document.getElementById('toggle-all-events');
  const showAllBtn = document.getElementById('show-all-events');

  let hotOnly = false;
  let showingAll = false;
  let previewCache = null;
  let previewPromise = null;

  function loadPreviews() {
    if (previewCache) return Promise.resolve(previewCache);
    if (!previewEndpoint) return Promise.resolve({});
    if (!previewPromise) {
      previewPromise = fetch(previewEndpoint)
        .then((res) => (res.ok ? res.json() : {}))
        .then((data) => {
          previewCache = data || {};
          return previewCache;
        })
        .catch(() => ({}));
    }
    return previewPromise;
  }

  function renderDrawer(slug, data, href) {
    const drawer = document.createElement('div');
    drawer.className = 'event-row-drawer';

    if (!data) {
      const p = document.createElement('p');
      p.className = 'small-muted';
      p.style.margin = '0';
      p.textContent = '無摘要資料，請點擊標題閱讀完整版面。';
      drawer.appendChild(p);
      return drawer;
    }

    if (data.s) {
      const sum = document.createElement('p');
      sum.className = 'event-summary';
      sum.textContent = data.s;
      drawer.appendChild(sum);
    }

    if (Array.isArray(data.h) && data.h.length > 0) {
      const ul = document.createElement('ul');
      ul.className = 'highlights-list';
      data.h.forEach((hl) => {
        const li = document.createElement('li');
        li.textContent = hl;
        ul.appendChild(li);
      });
      drawer.appendChild(ul);
    }

    if (Array.isArray(data.c) && data.c.length > 0) {
      const cl = document.createElement('div');
      cl.className = 'small-muted';
      cl.style.marginBottom = '6px';
      const strong = document.createElement('strong');
      strong.textContent = '框架分群：';
      cl.appendChild(strong);
      cl.appendChild(
        document.createTextNode(
          data.c.map((fc) => `群組 ${fc.id}（${fc.src.join('、')}）`).join(' ／ ')
        )
      );
      drawer.appendChild(cl);
    }

    if (Array.isArray(data.a) && data.a.length > 0) {
      const pl = document.createElement('div');
      pl.className = 'preview-list';
      data.a.forEach((art) => {
        const item = document.createElement('div');
        item.className = 'preview-item';
        const s = document.createElement('strong');
        s.textContent = art.src;
        const t = document.createElement('span');
        t.textContent = art.t;
        item.appendChild(s);
        item.appendChild(t);
        pl.appendChild(item);
      });
      drawer.appendChild(pl);
    }

    const footer = document.createElement('div');
    footer.className = 'row-footer';

    const tags = document.createElement('div');
    tags.className = 'entity-tags';
    (data.e || []).forEach((ent) => {
      const span = document.createElement('span');
      span.textContent = `#${ent}`;
      tags.appendChild(span);
    });
    footer.appendChild(tags);

    if (href) {
      const link = document.createElement('a');
      link.href = href;
      link.className = 'btn-link';
      link.textContent = '翻閱完整對照版 →';
      footer.appendChild(link);
    }

    drawer.appendChild(footer);
    return drawer;
  }

  async function setRowExpanded(row, expanded) {
    const btn = row.querySelector('.expand-row-btn');
    if (!btn) return;
    let drawer = row.querySelector('.event-row-drawer');

    if (expanded) {
      btn.disabled = true;
      if (!drawer) {
        btn.textContent = '載入中…';
        const slug = row.getAttribute('data-slug') || '';
        const href = row.querySelector('.event-row-link')?.getAttribute('href') || '';
        const map = await loadPreviews();
        drawer = renderDrawer(slug, map[slug], href);
        row.appendChild(drawer);
      }
      drawer.hidden = false;
      btn.disabled = false;
      btn.setAttribute('aria-expanded', 'true');
      btn.textContent = '收合';
    } else {
      if (drawer) drawer.hidden = true;
      btn.setAttribute('aria-expanded', 'false');
      btn.textContent = '展開';
    }
  }

  rows.forEach((row) => {
    const btn = row.querySelector('.expand-row-btn');
    if (!btn) return;
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const isOpen = btn.getAttribute('aria-expanded') === 'true';
      setRowExpanded(row, !isOpen);
    });
  });

  function applyFilters() {
    const q = (searchInput && searchInput.value ? searchInput.value : '').trim().toLowerCase();
    const filtering = Boolean(q) || hotOnly;

    if (frontPageSection) {
      frontPageSection.hidden = filtering;
    }

    rows.forEach((row) => {
      const isFrontLeadOnly = row.getAttribute('data-frontpage') === 'true';
      const count = Number(row.getAttribute('data-source-count') || '0');
      const text = row.getAttribute('data-search') || '';
      const matchHot = !hotOnly || count >= 5;
      const matchQuery = !q || text.includes(q);
      // Top 3 lead stories stay in the frontpage grid unless user actively filters/searches
      const matchLeadPlacement = filtering || !isFrontLeadOnly;
      const matchLimit =
        filtering || showingAll || row.getAttribute('data-initial-hidden') !== 'true';
      row.hidden = !(matchHot && matchQuery && matchLeadPlacement && matchLimit);
    });

    if (showAllBtn) {
      showAllBtn.hidden = filtering || showingAll;
    }
  }

  if (searchInput) searchInput.addEventListener('input', applyFilters);
  if (hotBtn) {
    hotBtn.addEventListener('click', () => {
      hotOnly = !hotOnly;
      hotBtn.classList.toggle('active', hotOnly);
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
        const btn = row.querySelector('.expand-row-btn');
        return btn && btn.getAttribute('aria-expanded') !== 'true';
      });
      if (anyClosed) {
        await loadPreviews();
      }
      await Promise.all(visible.map((row) => setRowExpanded(row, anyClosed)));
      toggleBtn.textContent = anyClosed ? '全部收合' : '全部展開';
    });
  }
})();
