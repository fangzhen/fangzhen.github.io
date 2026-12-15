(() => {
  const toolbar = document.querySelector('.tags-toolbar');
  const searchInput = document.getElementById('tag-filter-input');
  const activeBar = document.getElementById('tag-active-bar');
  const activeName = document.getElementById('tag-active-name');
  const clearBtn = document.getElementById('tag-clear-btn');
  const emptyState = document.getElementById('tags-empty-state');
  const pills = Array.from(document.querySelectorAll('.tag-cloud .tag-pill'));
  const sections = Array.from(document.querySelectorAll('.tag-sections .tag-section'));

  if (!toolbar || pills.length === 0 || sections.length === 0) return;

  toolbar.hidden = false;

  const validTags = new Set(sections.map((section) => section.dataset.tag));
  let activeTag = null;
  let query = '';

  const readInitialTag = () => {
    const params = new URLSearchParams(window.location.search);
    const paramTag = params.get('tag');
    if (paramTag && validTags.has(paramTag)) {
      return paramTag;
    }
    if (window.location.hash.startsWith('#tag-')) {
      const targetId = window.location.hash.slice(1);
      const match = sections.find((section) => section.id === targetId);
      if (match) return match.dataset.tag;
    }
    return null;
  };

  const syncUrl = () => {
    const url = new URL(window.location.href);
    if (activeTag) {
      url.searchParams.set('tag', activeTag);
      url.hash = '';
    } else {
      url.searchParams.delete('tag');
      if (url.hash.startsWith('#tag-')) {
        url.hash = '';
      }
    }
    window.history.replaceState(null, '', url.pathname + url.search + url.hash);
  };

  const applyFilter = () => {
    const q = query.trim().toLowerCase();

    for (const pill of pills) {
      const tag = pill.dataset.tag;
      const isSelected = activeTag === tag;
      pill.classList.toggle('is-active', isSelected);
      pill.setAttribute('aria-pressed', isSelected ? 'true' : 'false');
    }

    if (activeTag) {
      activeBar.hidden = false;
      activeName.textContent = activeTag;
    } else {
      activeBar.hidden = true;
      activeName.textContent = '';
    }

    let visibleSections = 0;

    for (const section of sections) {
      const tag = section.dataset.tag;
      const tagMatchesSelection = !activeTag || tag === activeTag;
      if (!tagMatchesSelection) {
        section.hidden = true;
        continue;
      }

      const items = Array.from(section.querySelectorAll('.tag-article-item'));
      const tagMatchesQuery = !q || tag.toLowerCase().includes(q);
      let visibleItems = 0;

      for (const item of items) {
        const title = item.dataset.title || '';
        const show = !q || tagMatchesQuery || title.includes(q);
        item.hidden = !show;
        if (show) visibleItems += 1;
      }

      section.hidden = visibleItems === 0;
      if (visibleItems > 0) visibleSections += 1;
    }

    emptyState.hidden = visibleSections > 0;
  };

  for (const pill of pills) {
    pill.addEventListener('click', (event) => {
      event.preventDefault();
      const tag = pill.dataset.tag;
      activeTag = activeTag === tag ? null : tag;
      syncUrl();
      applyFilter();
    });
  }

  clearBtn.addEventListener('click', () => {
    activeTag = null;
    query = '';
    searchInput.value = '';
    syncUrl();
    applyFilter();
  });

  searchInput.addEventListener('input', () => {
    query = searchInput.value;
    applyFilter();
  });

  activeTag = readInitialTag();
  applyFilter();
})();
