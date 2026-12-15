(() => {
  const dropdowns = Array.from(document.querySelectorAll('.site-nav .nav-dropdown'));
  if (dropdowns.length === 0) return;

  const mobileMedia = window.matchMedia('(max-width: 600px)');
  const closeTimers = new WeakMap();
  const hoverOpenedAt = new WeakMap();

  const cancelClose = (dd) => {
    const timer = closeTimers.get(dd);
    if (timer) {
      clearTimeout(timer);
      closeTimers.delete(dd);
    }
  };

  const closeAll = (except = null) => {
    for (const dd of dropdowns) {
      if (dd !== except) {
        cancelClose(dd);
        if (dd.open) dd.open = false;
      }
    }
  };

  const isMouseHover = (event) => event.pointerType === 'mouse' && !mobileMedia.matches;

  for (const dd of dropdowns) {
    const summary = dd.querySelector('summary');
    if (summary) {
      summary.addEventListener('click', (event) => {
        const openedAt = hoverOpenedAt.get(dd) || 0;
        if (dd.open && performance.now() - openedAt < 300) {
          event.preventDefault();
          return;
        }
        if (!dd.open) {
          closeAll(dd);
        }
      });
    }

    dd.addEventListener('pointerenter', (event) => {
      if (!isMouseHover(event)) return;
      cancelClose(dd);
      closeAll(dd);
      if (!dd.open) {
        dd.open = true;
        hoverOpenedAt.set(dd, performance.now());
      }
    });

    dd.addEventListener('pointerleave', (event) => {
      if (!isMouseHover(event)) return;
      cancelClose(dd);
      const timer = setTimeout(() => {
        dd.open = false;
        closeTimers.delete(dd);
      }, 120);
      closeTimers.set(dd, timer);
    });

    dd.addEventListener('toggle', () => {
      if (dd.open) {
        closeAll(dd);
      }
    });
  }

  document.addEventListener('click', (event) => {
    if (!event.target.closest('.site-nav .nav-dropdown')) {
      closeAll();
    }
  });

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    const openDropdown = dropdowns.find((dd) => dd.open);
    if (!openDropdown) return;
    cancelClose(openDropdown);
    openDropdown.open = false;
    const summary = openDropdown.querySelector('summary');
    if (summary) summary.focus();
  });
})();
