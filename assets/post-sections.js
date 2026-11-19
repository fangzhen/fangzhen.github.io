(() => {
  const article = document.querySelector('.post-content');
  if (!article) return;

  const setExpanded = new Map();
  let sequence = 0;
  let heading = null;
  let content = [];

  function addSection() {
    if (!heading || !content.some(node => node.nodeType === Node.ELEMENT_NODE ||
        (node.nodeType === Node.TEXT_NODE && node.textContent.trim()))) return;

    const body = document.createElement('div');
    body.className = 'post-section-body';
    do {
      body.id = `post-section-body-${++sequence}`;
    } while (document.getElementById(body.id));
    heading.after(body);
    body.append(...content);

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
    heading.prepend(button);
    setExpanded.set(heading, update);
    setExpanded.set(body, update);
  }

  for (const node of [...article.childNodes]) {
    if (node.nodeType === Node.ELEMENT_NODE && node.matches('h1, h2, .toc-toggle, #markdown-toc, .footnotes')) {
      addSection();
      heading = node.matches('h2') ? node : null;
      content = [];
    } else if (heading) {
      content.push(node);
    }
  }
  addSection();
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
    const expand = setExpanded.get(target) || setExpanded.get(target.closest('.post-section-body'));
    if (expand?.(true)) return target;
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
