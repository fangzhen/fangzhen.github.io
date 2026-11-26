(() => {
  const article = document.querySelector('.post-content');
  if (!article) return;

  function addColumnResizers(table) {
    const headers = table.tHead?.rows[0]?.cells;
    if (!headers?.length || table.querySelector(':scope > colgroup, :scope > col')) return;
    if ([...table.rows].some(row => row.cells.length !== headers.length ||
      [...row.cells].some(cell => cell.colSpan !== 1 || cell.rowSpan !== 1))) return;

    const columns = document.createElement('colgroup');
    const handles = [];
    let widths;
    let borderWidth;
    let minimums;
    let maximums;
    let drag;

    function setWidth(index, getWidth) {
      if (!widths) {
        const measured = Array.from(headers, cell => cell.getBoundingClientRect().width);
        if (measured.some(width => !width)) return;
        widths = measured;
        borderWidth = table.getBoundingClientRect().width - widths.reduce((sum, width) => sum + width, 0);
        minimums = widths.map(width => Math.min(48, width));
        maximums = widths.map(width => Math.max(4096, width));
        widths.forEach((width, i) => {
          columns.children[i].style.setProperty('--post-column-width', `${width}px`);
          handles[i].setAttribute('aria-valuemin', Math.round(minimums[i]));
          handles[i].setAttribute('aria-valuemax', Math.round(maximums[i]));
          handles[i].setAttribute('aria-valuenow', Math.round(width));
        });
        table.insertBefore(columns, table.tHead);
        table.classList.add('post-table-resized');
      }
      const width = Math.max(minimums[index], Math.min(maximums[index], getWidth(widths[index])));
      widths[index] = width;
      columns.children[index].style.setProperty('--post-column-width', `${width}px`);
      handles[index].setAttribute('aria-valuenow', Math.round(width));
      table.style.setProperty('--post-table-width', `${widths.reduce((sum, width) => sum + width, borderWidth)}px`);
    }

    Array.from(headers).forEach((cell, index) => {
      columns.append(document.createElement('col'));
      const handle = document.createElement('span');
      handle.className = 'post-column-resizer';
      handle.tabIndex = 0;
      handle.setAttribute('role', 'separator');
      handle.setAttribute('aria-orientation', 'vertical');
      handle.setAttribute('aria-label', `调整列宽：${cell.textContent.trim() || `第 ${index + 1} 列`}`);
      cell.classList.add('post-column-resizable');
      cell.append(handle);
      handles.push(handle);

      handle.addEventListener('focus', () => {
        if (widths) return;
        const width = Math.round(cell.getBoundingClientRect().width);
        handle.setAttribute('aria-valuemin', Math.min(48, width));
        handle.setAttribute('aria-valuemax', Math.max(4096, width));
        handle.setAttribute('aria-valuenow', width);
      });
      handle.addEventListener('keydown', event => {
        if (drag || (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight')) return;
        event.preventDefault();
        event.stopPropagation();
        const step = event.shiftKey ? 32 : 8;
        setWidth(index, width => width + (event.key === 'ArrowRight' ? step : -step));
      });
      handle.addEventListener('pointerdown', event => {
        if (event.button !== 0 || drag) return;
        event.preventDefault();
        handle.setPointerCapture(event.pointerId);
        drag = { handle, id: event.pointerId, x: event.clientX, width: cell.getBoundingClientRect().width };
      });
      handle.addEventListener('pointermove', event => {
        if (drag?.handle !== handle || drag.id !== event.pointerId) return;
        const delta = event.clientX - drag.x;
        if (!delta && !drag.moved) return;
        drag.moved = true;
        setWidth(index, () => drag.width + delta);
      });
      handle.addEventListener('lostpointercapture', event => {
        if (drag?.handle === handle && drag.id === event.pointerId) drag = undefined;
      });
    });
  }

  const tables = article.querySelectorAll('table:not(.rouge-table)');
  if (tables.length) {
    const resize = new ResizeObserver(entries => {
      const scrollers = new Set(entries.map(({ target }) => target.closest('.post-table-scroll')));
      for (const scroller of scrollers) {
        const scrollable = scroller.clientWidth > 0 && scroller.scrollWidth > scroller.clientWidth;
        if (scrollable) {
          scroller.tabIndex = 0;
          scroller.setAttribute('role', 'region');
          scroller.setAttribute('aria-label', '可横向滚动的表格');
        } else {
          scroller.removeAttribute('tabindex');
          scroller.removeAttribute('role');
          scroller.removeAttribute('aria-label');
        }
      }
    });
    for (const table of tables) {
      const scroller = document.createElement('div');
      scroller.className = 'post-table-scroll';
      table.before(scroller);
      scroller.append(table);
      addColumnResizers(table);
      resize.observe(scroller);
      resize.observe(table);
    }
  }

  const setExpanded = new Map();
  const sections = [];
  let sequence = 0;

  function startSection(heading) {
    const body = document.createElement('div');
    body.className = 'post-section-body';
    heading.after(body);
    sections.push({ heading, body });
  }

  function finishSection() {
    const { heading, body } = sections.pop();
    if (!body.firstElementChild && !body.textContent.trim()) {
      body.replaceWith(...body.childNodes);
      return;
    }

    let id;
    do {
      id = `post-section-body-${++sequence}`;
    } while (document.getElementById(id));
    body.id = id;

    const button = document.createElement('button');
    const title = heading.textContent.trim();
    button.type = 'button';
    button.className = 'post-section-toggle';
    button.setAttribute('aria-controls', body.id);

    function update(expanded) {
      const changed = body.hidden === expanded;
      body.hidden = !expanded;
      body.inert = !expanded;
      button.setAttribute('aria-expanded', String(expanded));
      button.setAttribute('aria-label', `${expanded ? '收起' : '展开'}章节：${title}`);
      if (changed) article.dispatchEvent(new Event('post:section-toggle', { bubbles: true }));
      return changed;
    }

    button.addEventListener('click', () => update(body.hidden));
    update(true);
    heading.append(button);
    setExpanded.set(heading, update);
    setExpanded.set(body, update);
  }

  for (const node of [...article.childNodes]) {
    if (node.nodeType === Node.ELEMENT_NODE) {
      if (node.matches('.toc-toggle, #markdown-toc, .footnotes')) {
        while (sections.length) finishSection();
        continue;
      }
      if (node.matches('h1, h2, h3, h4, h5, h6')) {
        while (sections.length && sections.at(-1).heading.tagName >= node.tagName) finishSection();
        sections.at(-1)?.body.append(node);
        startSection(node);
        continue;
      }
    }
    sections.at(-1)?.body.append(node);
  }
  while (sections.length) finishSection();
  if (!setExpanded.size) return;

  function reveal(hash) {
    if (!hash) return;
    let id;
    try {
      id = decodeURIComponent(hash.slice(1));
    } catch {
      return;
    }
    const target = document.getElementById(id);
    if (!target) return;
    let changed = setExpanded.get(target)?.(true);
    for (let body = target.parentElement?.closest('.post-section-body'); body;
        body = body.parentElement?.closest('.post-section-body')) {
      if (setExpanded.get(body)(true)) changed = true;
    }
    if (changed) return target;
  }

  document.addEventListener('click', event => {
    if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey ||
        event.shiftKey || event.altKey) return;
    const link = event.target.closest('a[href]');
    if (!(link instanceof HTMLAnchorElement) || (link.target && link.target !== '_self') ||
        link.hasAttribute('download')) return;
    if (link.origin === location.origin && link.pathname === location.pathname &&
        link.search === location.search) reveal(link.hash);
  });

  function revealLocation() {
    reveal(location.hash)?.scrollIntoView();
  }

  window.addEventListener('hashchange', revealLocation);
  revealLocation();
})();
