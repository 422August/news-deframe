interface LensClaimSource {
  source: string;
  text: string;
  url?: string;
}

interface LensClaim {
  representative: string;
  coverage_count: number;
  total_articles: number;
  coverage_category: string;
  outlets_present: string[];
  outlets_absent: string[];
  source_sentences: LensClaimSource[];
}

function initEventTabsAndClaims(): void {
  const tabBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.tab-btn[data-tab]'));
  const panels = Array.from(document.querySelectorAll<HTMLElement>('.tab-panel[data-panel]'));
  function activateTab(btn: HTMLButtonElement, moveFocus = false): void {
    const target = btn.dataset.tab;
    for (const b of tabBtns) {
      const active = b.dataset.tab === target;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', active ? 'true' : 'false');
      b.setAttribute('tabindex', active ? '0' : '-1');
    }
    for (const p of panels) {
      p.hidden = p.dataset.panel !== target;
    }
    if (moveFocus) btn.focus();
  }

  for (const [idx, btn] of tabBtns.entries()) {
    btn.addEventListener('click', () => activateTab(btn));
    btn.addEventListener('keydown', (e) => {
      if (tabBtns.length < 2) return;
      let nextIdx: number | null = null;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabBtns.length;
      else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabBtns.length) % tabBtns.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabBtns.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        activateTab(tabBtns[nextIdx], true);
      }
    });
  }

  const claimBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-claim-filter]'));
  const claimItems = Array.from(document.querySelectorAll<HTMLElement>('#claims-list .claim-row'));
  for (const btn of claimBtns) {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.claimFilter;
      for (const b of claimBtns) {
        const active = b === btn;
        b.classList.toggle('active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      }
      for (const el of claimItems) {
        el.hidden = mode !== 'all' && el.dataset.claimType !== mode;
      }
    });
  }
}

function initShareButton(): void {
  const shareBtn = document.getElementById('share-event-btn') as HTMLButtonElement | null;
  if (!shareBtn) return;

  const isEn = document.documentElement.lang.toLowerCase().startsWith('en');
  const title = shareBtn.dataset.title || document.title;
  const text = shareBtn.dataset.summary || '';
  const url = window.location.href;
  const defaultLabel = shareBtn.textContent || (isEn ? 'Share Comparison' : '分享此對照');

  shareBtn.addEventListener('click', async () => {
    if (navigator.share) {
      try {
        await navigator.share({ title, text, url });
        return;
      } catch {
        // User cancelled or share failed; fall back to clipboard copy below.
      }
    }
    try {
      await navigator.clipboard.writeText(url);
      shareBtn.textContent = isEn ? 'Link Copied ✓' : '已複製連結 ✓';
      window.setTimeout(() => {
        shareBtn.textContent = defaultLabel;
      }, 2000);
    } catch {
      window.prompt(isEn ? 'Copy link to share:' : '複製連結分享：', url);
    }
  });
}

function renderClaimBlock(titleText: string, items: LensClaim[], emptyText: string): HTMLElement {
  const isEn = document.documentElement.lang.toLowerCase().startsWith('en');
  const wrap = document.createElement('div');
  wrap.className = 'lens-group';

  const h3 = document.createElement('h3');
  h3.className = 'lens-group-title';
  h3.textContent = isEn ? `${titleText} (${items.length})` : `${titleText}（${items.length}）`;
  wrap.appendChild(h3);

  if (items.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'small-muted';
    empty.style.margin = '0';
    empty.textContent = emptyText;
    wrap.appendChild(empty);
    return wrap;
  }

  const ul = document.createElement('ul');
  ul.className = 'lens-list';
  for (const cl of items) {
    const li = document.createElement('li');

    const rep = document.createElement('div');
    rep.className = 'lens-claim-rep';
    rep.textContent = cl.representative;
    li.appendChild(rep);

    const meta = document.createElement('div');
    meta.className = 'small-muted';
    meta.appendChild(
      document.createTextNode(
        isEn
          ? `Reported by ${cl.coverage_count}/${cl.total_articles} outlets: ${cl.outlets_present.join(', ')}`
          : `見於 ${cl.coverage_count}/${cl.total_articles} 家：${cl.outlets_present.join('、')}`
      )
    );

    const links = cl.source_sentences.filter((ss) => {
      if (!ss.url) return false;
      try {
        const u = new URL(ss.url);
        return u.protocol === 'http:' || u.protocol === 'https:';
      } catch {
        return false;
      }
    });
    if (links.length > 0) {
      meta.appendChild(document.createTextNode(isEn ? ' | Sources: ' : ' ｜ 原文：'));
      links.forEach((ss, idx) => {
        if (idx > 0) meta.appendChild(document.createTextNode(' · '));
        const a = document.createElement('a');
        a.href = ss.url!;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = `${ss.source} ↗`;
        meta.appendChild(a);
      });
    }
    li.appendChild(meta);
    ul.appendChild(li);
  }
  wrap.appendChild(ul);
  return wrap;
}

function initMissingPerspectiveLens(): void {
  const select = document.getElementById('lens-outlet-select') as HTMLSelectElement | null;
  const output = document.getElementById('lens-output');
  const clearBtn = document.getElementById('lens-clear-btn') as HTMLButtonElement | null;
  const dataEl = document.getElementById('event-claims-json');
  if (!select || !output || !dataEl) return;

  let claims: LensClaim[] = [];
  try {
    claims = JSON.parse(dataEl.textContent || '[]') as LensClaim[];
  } catch {
    claims = [];
  }

  function updateView(outlet: string): void {
    if (!output) return;
    const isEn = document.documentElement.lang.toLowerCase().startsWith('en');
    output.innerHTML = '';
    if (!outlet) {
      output.hidden = true;
      if (clearBtn) clearBtn.hidden = true;
      return;
    }

    const missing = claims.filter((cl) => cl.outlets_absent.includes(outlet));
    const uniqueToOutlet = claims.filter(
      (cl) => cl.outlets_present.includes(outlet) && cl.coverage_count === 1
    );

    output.appendChild(
      renderClaimBlock(
        isEn
          ? `Claims reported by other outlets but absent in ${outlet}`
          : `其他媒體有報導、${outlet} 未見之主張`,
        missing,
        isEn
          ? `${outlet} covered all cross-outlet claims identified in this event.`
          : `本次收錄的跨媒體主張中，${outlet} 皆有涵蓋。`
      )
    );
    output.appendChild(
      renderClaimBlock(
        isEn ? `Details unique to ${outlet}` : `僅 ${outlet} 獨有之細節`,
        uniqueToOutlet,
        isEn
          ? `No single-outlet claims were unique to ${outlet} in this event.`
          : `${outlet} 本次未見僅單一媒體獨有之主張。`
      )
    );
    output.hidden = false;
    if (clearBtn) clearBtn.hidden = false;
  }

  select.addEventListener('change', () => updateView(select.value));
  if (clearBtn) {
    clearBtn.addEventListener('click', () => {
      select.value = '';
      updateView('');
    });
  }
}

function initDispatchClusterFilter(): void {
  const buttons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('[data-dispatch-cluster-filter]')
  );
  const rows = Array.from(
    document.querySelectorAll<HTMLElement>('.dispatch-list .dispatch-row')
  );
  if (buttons.length === 0 || rows.length === 0) return;

  for (const btn of buttons) {
    btn.addEventListener('click', () => {
      const target = btn.dataset.dispatchClusterFilter || 'all';
      for (const b of buttons) {
        const active = b === btn;
        b.classList.toggle('active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      }
      for (const row of rows) {
        row.hidden = target !== 'all' && row.dataset.clusterId !== target;
      }
    });
  }
}

initEventTabsAndClaims();
initDispatchClusterFilter();
initShareButton();
initMissingPerspectiveLens();
