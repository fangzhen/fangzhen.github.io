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

    const resizeHandle = document.createElement('button');
    resizeHandle.type = 'button';
    resizeHandle.className = 'mermaid-resize-handle';
    resizeHandle.hidden = true;
    resizeHandle.setAttribute('aria-label', `等比例调整图表 ${index + 1} 的显示区域`);
    resizeHandle.title = '拖动等比例调整区域 · 方向键调整 · Home 恢复正文宽度';
    resizeHandle.textContent = '⤢';
    stage.appendChild(resizeHandle);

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
      <button type="button" data-action="reset-size">恢复正文宽度</button>
      <button type="button" data-action="toggle">完成</button>
      <span>拖动右上角调整区域 · Ctrl/⌘ + 滚轮缩放图形</span>`;
    container.prepend(toolbar);
    const toggle = toolbar.querySelector('[data-action="toggle"]');
    let panZoom = null;
    let active = false;
    let resizeDrag = null;
    let previousWidth = 0;
    let previousHeight = 0;

    function sizeDiagram(natural = false) {
      const { width, height, viewBox, realZoom } = panZoom.getSizes();
      const scale = natural ? 1 : Math.min(1, width / viewBox.width, height / viewBox.height);
      panZoom.zoom(panZoom.getZoom() * scale / realZoom).center();
    }

    function setActive(enabled, focus = true) {
      active = enabled;
      container.classList.toggle('is-active', active);
      trigger.hidden = active;
      resizeHandle.hidden = !active;
      if (!active) stopResize();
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
          previousWidth = stage.clientWidth;
          previousHeight = stage.clientHeight;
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
        if (action === 'reset-size') {
          resetStageWidth();
          sizeDiagram();
        }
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

    const viewportGutter = 16;

    function maximumStageWidth() {
      return Math.max(1, document.documentElement.clientWidth - 2 * viewportGutter);
    }

    function layoutStage() {
      if (stage.style.getPropertyValue('--mermaid-stage-width')) {
        stage.style.setProperty('--mermaid-stage-max-width', `${maximumStageWidth()}px`);
        const bounds = container.getBoundingClientRect();
        const halfWidth = stage.getBoundingClientRect().width / 2;
        const center = bounds.left + bounds.width / 2;
        // Keep the stage centered on the article until a viewport edge would clip it.
        const leftLimit = viewportGutter + halfWidth;
        const rightLimit = document.documentElement.clientWidth - leftLimit;
        stage.style.setProperty('--mermaid-stage-center', `${Math.max(leftLimit, Math.min(rightLimit, center)) - bounds.left}px`);
        stage.classList.toggle('is-expanded', 2 * halfWidth > bounds.width);
      } else {
        stage.style.removeProperty('--mermaid-stage-center');
        stage.style.removeProperty('--mermaid-stage-max-width');
        stage.classList.remove('is-expanded');
      }
      resizeDiagram();
    }

    function resetStageWidth() {
      stage.style.removeProperty('--mermaid-stage-width');
      layoutStage();
    }

    function setStageWidth(width) {
      const maximum = maximumStageWidth();
      const minimum = Math.min(240, container.clientWidth, maximum);
      stage.style.setProperty('--mermaid-stage-width', `${Math.max(minimum, Math.min(maximum, width))}px`);
      layoutStage();
    }

    function stopResize() {
      if (!resizeDrag) return;
      const { pointerId } = resizeDrag;
      resizeDrag = null;
      if (resizeHandle.hasPointerCapture(pointerId)) resizeHandle.releasePointerCapture(pointerId);
    }

    resizeHandle.addEventListener('pointerdown', event => {
      if (!active || event.button !== 0 || resizeDrag) return;
      event.preventDefault();
      resizeHandle.focus({ preventScroll: true });
      const { width, height } = stage.getBoundingClientRect();
      resizeDrag = { pointerId: event.pointerId, x: event.clientX, y: event.clientY, width, ratio: width / height };
      resizeHandle.setPointerCapture(event.pointerId);
    });
    resizeHandle.addEventListener('pointermove', event => {
      if (!resizeDrag || event.pointerId !== resizeDrag.pointerId) return;
      const { x, y, width, ratio } = resizeDrag;
      // The stage expands around its horizontal center, so its right edge moves half as far.
      const delta = ((event.clientX - x) / 2 - (event.clientY - y) / ratio) / (0.25 + 1 / ratio ** 2);
      setStageWidth(width + delta);
    });
    for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      resizeHandle.addEventListener(name, event => {
        if (event.pointerId === resizeDrag?.pointerId) stopResize();
      });
    }
    resizeHandle.addEventListener('keydown', event => {
      if (!active) return;
      if (event.key === 'Home') {
        event.preventDefault();
        resetStageWidth();
        sizeDiagram();
      } else if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) {
        event.preventDefault();
        const direction = ['ArrowLeft', 'ArrowUp'].includes(event.key) ? -1 : 1;
        setStageWidth(stage.getBoundingClientRect().width + direction * (event.shiftKey ? 100 : 40));
      }
    });

    function resizeDiagram() {
      if (!panZoom) return;
      const { realZoom } = panZoom.getSizes();
      const nextWidth = stage.clientWidth;
      const nextHeight = stage.clientHeight;
      if (!nextWidth || !nextHeight || (nextWidth === previousWidth && nextHeight === previousHeight)) return;
      const pan = panZoom.getPan();
      const scale = nextWidth / previousWidth;
      panZoom.resize();
      panZoom.zoom(panZoom.getZoom() * realZoom * scale / panZoom.getSizes().realZoom);
      panZoom.pan({ x: pan.x * scale, y: pan.y * scale });
      previousWidth = nextWidth;
      previousHeight = nextHeight;
    }
    const observer = new ResizeObserver(layoutStage);
    observer.observe(stage);
    observer.observe(container);
    window.addEventListener('resize', layoutStage);
  });
}
