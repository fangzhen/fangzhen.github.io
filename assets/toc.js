(() => {
  const toc = document.querySelector('#markdown-toc');
  if (!toc) return;

  const desktop = window.matchMedia('(min-width: 1200px)');
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'toc-toggle';
  toggle.setAttribute('aria-controls', toc.id);
  toc.before(toggle);
  toc.classList.add('toc-collapsible');
  let expanded = true;
  const sections = Array.from(toc.querySelectorAll('a[href^="#"]'), link => ({
    link,
    heading: document.getElementById(decodeURIComponent(link.hash.slice(1)))
  })).filter(section => section.heading);
  let current = null;
  let pending = false;

  function followCurrent(force = false) {
    if (!desktop.matches || !expanded || !sections.length) return;

    let section = null;
    for (const candidate of sections) {
      if (candidate.heading.closest('.post-section-body[hidden]') ||
          !candidate.heading.getClientRects().length) continue;
      if (!section) section = candidate;
      if (candidate.heading.getBoundingClientRect().top > 80) break;
      section = candidate;
    }
    if (current === section && !force) return;
    if (current) current.link.removeAttribute('aria-current');
    current = section;
    if (!current) return;
    current.link.setAttribute('aria-current', 'location');

    const item = current.link.getBoundingClientRect();
    const box = toc.getBoundingClientRect();
    const top = box.top + 36;
    const bottom = box.bottom - 12;
    if (item.top < top) toc.scrollTop += item.top - top;
    else if (item.bottom > bottom) toc.scrollTop += item.bottom - bottom;
  }

  function scheduleFollow() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      followCurrent();
    });
  }

  function update() {
    toggle.hidden = !desktop.matches;
    toggle.innerHTML = `<span aria-hidden="true">${expanded ? '›' : '‹'}</span>`;
    toggle.setAttribute('aria-label', expanded ? '收起目录' : '展开目录');
    toggle.title = expanded ? '收起目录' : '展开目录';
    toggle.setAttribute('aria-expanded', String(expanded));
    toc.classList.toggle('toc-collapsed', desktop.matches && !expanded);
    followCurrent(true);
  }

  toggle.addEventListener('click', () => {
    expanded = !expanded;
    update();
  });
  desktop.addEventListener('change', update);
  window.addEventListener('scroll', scheduleFollow, { passive: true });
  document.addEventListener('post:section-toggle', scheduleFollow);
  window.addEventListener('resize', () => followCurrent(true));
  window.addEventListener('load', () => followCurrent(true));
  update();
})();
