export function initializeMermaidViewer() {
  document.querySelectorAll('.language-mermaid').forEach((container, index) => {
    const svg = container.querySelector('svg');
    const viewBox = svg?.viewBox.baseVal;
    if (!viewBox?.width || !viewBox.height) return;

    const naturalWidth = viewBox.width;
    svg.style.width = `${naturalWidth}px`;
    svg.style.height = 'auto';
    svg.style.maxWidth = '100%';
    if (typeof window.svgPanZoom !== 'function') return;

    container.classList.add('mermaid-preview');
    const stage = document.createElement('div');
    stage.className = 'mermaid-inline-stage';
    svg.before(stage);
    stage.appendChild(svg);

    const trigger = document.createElement('button');
    trigger.type = 'button';
    trigger.className = 'mermaid-preview-open';
    trigger.setAttribute('aria-label', `调整图表 ${index + 1}`);
    trigger.setAttribute('aria-expanded', 'false');
    trigger.innerHTML = '<span aria-hidden="true">点击调整</span>';
    stage.appendChild(trigger);

    const toolbar = document.createElement('div');
    toolbar.className = 'mermaid-inline-toolbar';
    toolbar.setAttribute('role', 'group');
    toolbar.setAttribute('aria-label', `图表 ${index + 1} 控制`);
    toolbar.hidden = true;
    toolbar.innerHTML = `
      <button type="button" data-action="out" aria-label="缩小">−</button>
      <button type="button" data-action="in" aria-label="放大">+</button>
      <button type="button" data-action="fit">完整显示</button>
      <button type="button" data-action="natural">原始大小</button>
      <button type="button" data-action="toggle">完成</button>
      <span>滚轮滚动页面 · Ctrl/⌘ + 滚轮缩放</span>`;
    container.prepend(toolbar);
    const toggle = toolbar.querySelector('[data-action="toggle"]');
    let panZoom = null;
    let active = false;

    function sizeDiagram(natural = false) {
      const { width, height, viewBox, realZoom } = panZoom.getSizes();
      const scale = natural ? 1 : Math.min(1, width / viewBox.width, height / viewBox.height);
      panZoom.zoom(panZoom.getZoom() * scale / realZoom).center();
    }

    function setActive(enabled, focus = true) {
      active = enabled;
      container.classList.toggle('is-active', active);
      trigger.hidden = active;
      trigger.setAttribute('aria-expanded', String(active));
      toggle.textContent = active ? '完成' : '继续调整';
      toolbar.querySelectorAll('button:not([data-action="toggle"])').forEach(button => {
        button.disabled = !active;
      });
      if (active) {
        panZoom.enablePan().enableDblClickZoom();
      } else {
        panZoom.disablePan().disableDblClickZoom();
      }
      if (focus) (active ? toggle : trigger).focus({ preventScroll: true });
    }

    function activate() {
      if (!panZoom) {
        const height = svg.getBoundingClientRect().height;
        const attributes = Array.from(svg.attributes, attribute => attribute.cloneNode());
        const viewport = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        // A dedicated wrapper preserves Mermaid's own groups and transforms.
        viewport.append(...svg.childNodes);
        svg.append(viewport);
        stage.style.aspectRatio = `${stage.clientWidth} / ${height}`;
        stage.classList.add('is-initialized');
        try {
          const fitScale = Math.min(stage.clientWidth / naturalWidth, 1);
          panZoom = window.svgPanZoom(svg, {
            viewportSelector: viewport,
            controlIconsEnabled: false,
            mouseWheelZoomEnabled: false,
            fit: true,
            center: true,
            minZoom: 0.000001,
            maxZoom: Math.max(16, 4 / fitScale),
          });
          panZoom.updateBBox();
          sizeDiagram();
        } catch (error) {
          panZoom?.destroy();
          panZoom = null;
          viewport.replaceWith(...viewport.childNodes);
          for (const attribute of Array.from(svg.attributes)) svg.removeAttributeNode(attribute);
          for (const attribute of attributes) svg.setAttributeNodeNS(attribute);
          stage.style.removeProperty('aspect-ratio');
          stage.classList.remove('is-initialized');
          console.error('Unable to initialize Mermaid controls:', error);
          return;
        }
        toolbar.hidden = false;
      }
      setActive(true);
    }

    trigger.addEventListener('click', activate);
    toolbar.addEventListener('click', event => {
      const action = event.target.closest('button')?.dataset.action;
      if (action === 'toggle') {
        setActive(!active);
      } else if (active) {
        if (action === 'in') panZoom.zoomIn();
        if (action === 'out') panZoom.zoomOut();
        if (action === 'fit' || action === 'natural') sizeDiagram(action === 'natural');
      }
    });
    container.addEventListener('keydown', event => {
      if (event.key === 'Escape' && active) {
        event.preventDefault();
        setActive(false);
      }
    });
    stage.addEventListener('wheel', event => {
      if (!active || !(event.ctrlKey || event.metaKey)) return;
      event.preventDefault();
      const rect = svg.getBoundingClientRect();
      const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1);
      panZoom.zoomAtPointBy(Math.exp(-Math.max(-100, Math.min(100, delta)) * 0.002), {
        x: event.clientX - rect.left,
        y: event.clientY - rect.top,
      });
    }, { passive: false });

    let previousWidth = 0;
    let previousHeight = 0;
    const observer = new ResizeObserver(() => {
      if (!panZoom) return;
      const { width, height, realZoom } = panZoom.getSizes();
      if (stage.clientWidth === previousWidth && stage.clientHeight === previousHeight) return;
      const pan = panZoom.getPan();
      panZoom.resize();
      panZoom.zoom(panZoom.getZoom() * realZoom / panZoom.getSizes().realZoom);
      panZoom.pan({
        x: pan.x + (panZoom.getSizes().width - width) / 2,
        y: pan.y + (panZoom.getSizes().height - height) / 2,
      });
      previousWidth = stage.clientWidth;
      previousHeight = stage.clientHeight;
    });
    observer.observe(stage);
  });
}
