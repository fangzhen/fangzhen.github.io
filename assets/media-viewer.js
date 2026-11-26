function attachViewer(container, content, media, natural, label) {
  if (container.classList.contains('media-viewer') || !natural.width || !natural.height) return;

  const stage = document.createElement('span');
  stage.className = 'media-viewer-stage';
  const surface = document.createElement('span');
  surface.className = 'media-viewer-surface';
  container.classList.add('media-viewer');
  container.classList.toggle('media-viewer-linked', content.matches('a'));
  content.before(stage);
  stage.append(surface);
  surface.append(content);

  const trigger = document.createElement('button');
  trigger.type = 'button';
  trigger.className = 'media-viewer-open';
  trigger.setAttribute('aria-label', `调整${label}`);
  trigger.setAttribute('aria-expanded', 'false');
  trigger.innerHTML = '<span aria-hidden="true">点击调整</span>';
  stage.appendChild(trigger);

  const resizeHandle = document.createElement('button');
  resizeHandle.type = 'button';
  resizeHandle.className = 'media-viewer-resize-handle';
  resizeHandle.hidden = true;
  resizeHandle.setAttribute('aria-label', `等比例调整${label}的显示区域`);
  resizeHandle.title = '拖动等比例调整区域 · 方向键调整 · Home 恢复正文宽度';
  resizeHandle.textContent = '⤢';
  stage.appendChild(resizeHandle);

  const toolbar = document.createElement('span');
  toolbar.className = 'media-viewer-toolbar';
  toolbar.setAttribute('role', 'group');
  toolbar.setAttribute('aria-label', `${label}控制`);
  toolbar.hidden = true;
  toolbar.innerHTML = `
    <button type="button" data-action="out" aria-label="缩小">−</button>
    <button type="button" data-action="in" aria-label="放大">+</button>
    <button type="button" data-action="fit">完整显示</button>
    <button type="button" data-action="natural">原始大小</button>
    <button type="button" data-action="reset-size">恢复正文宽度</button>
    <button type="button" data-action="done">完成</button>
    <span>拖动右上角调整区域 · Ctrl/⌘ + 滚轮缩放内容</span>`;
  stage.before(toolbar);
  const done = toolbar.querySelector('[data-action="done"]');
  let view = null;
  let active = false;
  let resizeDrag = null;
  let panDrag = null;
  let previousWidth = 0;
  let previousHeight = 0;

  function paint() {
    surface.style.setProperty('--media-transform', `translate(${view.x}px, ${view.y}px) scale(${view.scale})`);
  }

  function fitScale() {
    return Math.min(1, stage.clientWidth / natural.width, stage.clientHeight / natural.height);
  }

  function sizeMedia(original = false) {
    const scale = original ? 1 : fitScale();
    view = {
      scale,
      x: (stage.clientWidth - natural.width * scale) / 2,
      y: (stage.clientHeight - natural.height * scale) / 2,
    };
    paint();
  }

  function zoomBy(factor, x = stage.clientWidth / 2, y = stage.clientHeight / 2) {
    const scale = Math.max(fitScale() / 16, Math.min(16, view.scale * factor));
    const change = scale / view.scale;
    view = { scale, x: x - (x - view.x) * change, y: y - (y - view.y) * change };
    paint();
  }

  function setActive(enabled) {
    active = enabled;
    container.classList.toggle('is-active', active);
    toolbar.hidden = !active;
    trigger.hidden = active;
    resizeHandle.hidden = !active;
    if (!active) {
      stopResize();
      stopPan();
    }
    trigger.setAttribute('aria-expanded', String(active));
    (active ? done : trigger).focus({ preventScroll: true });
  }

  function activate() {
    if (!view) {
      const bounds = stage.getBoundingClientRect();
      const image = media.getBoundingClientRect();
      if (!bounds.width || !bounds.height || !image.width) return;
      stage.style.setProperty('--media-stage-ratio', `${bounds.width} / ${bounds.height}`);
      surface.style.setProperty('--media-natural-width', `${natural.width}px`);
      surface.style.setProperty('--media-natural-height', `${natural.height}px`);
      view = { scale: image.width / natural.width, x: image.left - bounds.left, y: image.top - bounds.top };
      paint();
      stage.classList.add('is-initialized');
      previousWidth = stage.clientWidth;
      previousHeight = stage.clientHeight;

      const observer = new ResizeObserver(layoutStage);
      observer.observe(stage);
      observer.observe(container);
      window.addEventListener('resize', layoutStage);
    }
    setActive(true);
  }

  trigger.addEventListener('click', activate);
  toolbar.addEventListener('click', event => {
    const action = event.target.closest('button')?.dataset.action;
    if (!active) return;
    if (action === 'done') {
      setActive(false);
    } else {
      if (action === 'in') zoomBy(1.25);
      if (action === 'out') zoomBy(0.8);
      if (action === 'fit' || action === 'natural') sizeMedia(action === 'natural');
      if (action === 'reset-size') {
        resetStageWidth();
        sizeMedia();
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
    const rect = stage.getBoundingClientRect();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1);
    zoomBy(Math.exp(-Math.max(-100, Math.min(100, delta)) * 0.002),
      event.clientX - rect.left, event.clientY - rect.top);
  }, { passive: false });

  const viewportGutter = 16;
  const printMode = window.matchMedia('print');

  function maximumStageWidth() {
    return Math.max(1, document.documentElement.clientWidth - 2 * viewportGutter);
  }

  function layoutStage() {
    if (printMode.matches) return;
    if (stage.style.getPropertyValue('--media-stage-width')) {
      stage.style.setProperty('--media-stage-max-width', `${maximumStageWidth()}px`);
      const bounds = container.getBoundingClientRect();
      const halfWidth = stage.getBoundingClientRect().width / 2;
      const center = bounds.left + bounds.width / 2;
      // Keep the stage centered on the article until a viewport edge would clip it.
      const leftLimit = viewportGutter + halfWidth;
      const rightLimit = document.documentElement.clientWidth - leftLimit;
      stage.style.setProperty('--media-stage-center', `${Math.max(leftLimit, Math.min(rightLimit, center)) - bounds.left}px`);
      stage.classList.toggle('is-expanded', 2 * halfWidth > bounds.width);
    } else {
      stage.style.removeProperty('--media-stage-center');
      stage.style.removeProperty('--media-stage-max-width');
      stage.classList.remove('is-expanded');
    }
    resizeMedia();
  }

  function resetStageWidth() {
    stage.style.removeProperty('--media-stage-width');
    layoutStage();
  }

  function setStageWidth(width) {
    const maximum = maximumStageWidth();
    const minimum = Math.min(240, container.clientWidth, maximum);
    stage.style.setProperty('--media-stage-width', `${Math.max(minimum, Math.min(maximum, width))}px`);
    layoutStage();
  }

  function stopResize() {
    if (!resizeDrag) return;
    const { pointerId } = resizeDrag;
    resizeDrag = null;
    if (resizeHandle.hasPointerCapture(pointerId)) resizeHandle.releasePointerCapture(pointerId);
  }

  resizeHandle.addEventListener('pointerdown', event => {
    if (!active || event.button !== 0 || resizeDrag || panDrag) return;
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
      sizeMedia();
    } else if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) {
      event.preventDefault();
      const direction = ['ArrowLeft', 'ArrowUp'].includes(event.key) ? -1 : 1;
      setStageWidth(stage.getBoundingClientRect().width + direction * (event.shiftKey ? 100 : 40));
    }
  });

  function resizeMedia() {
    const nextWidth = stage.clientWidth;
    const nextHeight = stage.clientHeight;
    if (!nextWidth || !nextHeight || (nextWidth === previousWidth && nextHeight === previousHeight)) return;
    const scale = nextWidth / previousWidth;
    view = { scale: view.scale * scale, x: view.x * scale, y: view.y * scale };
    paint();
    previousWidth = nextWidth;
    previousHeight = nextHeight;
  }

  function stopPan() {
    if (!panDrag) return;
    const { pointerId } = panDrag;
    panDrag = null;
    if (stage.hasPointerCapture(pointerId)) stage.releasePointerCapture(pointerId);
  }

  stage.addEventListener('pointerdown', event => {
    if (!active || event.button !== 0 || panDrag || resizeDrag || event.target.closest('button')) return;
    event.preventDefault();
    panDrag = { pointerId: event.pointerId, x: event.clientX, y: event.clientY };
    stage.setPointerCapture(event.pointerId);
  });
  stage.addEventListener('pointermove', event => {
    if (event.pointerId !== panDrag?.pointerId) return;
    view.x += event.clientX - panDrag.x;
    view.y += event.clientY - panDrag.y;
    panDrag.x = event.clientX;
    panDrag.y = event.clientY;
    paint();
  });
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    stage.addEventListener(name, event => {
      if (event.pointerId === panDrag?.pointerId) stopPan();
    });
  }
  stage.addEventListener('dblclick', event => {
    if (!active || event.target.closest('button')) return;
    const rect = stage.getBoundingClientRect();
    zoomBy(event.shiftKey ? 0.8 : 1.25, event.clientX - rect.left, event.clientY - rect.top);
  });
}

export function initializeMermaidViewers() {
  document.querySelectorAll('.language-mermaid > svg').forEach((svg, index) => {
    const { width, height } = svg.viewBox.baseVal;
    if (!width || !height) return;
    svg.style.width = `${width}px`;
    svg.style.maxWidth = '100%';
    svg.style.height = 'auto';
    attachViewer(svg.parentElement, svg, svg, { width, height }, `图表 ${index + 1}`);
  });
}

function isOnlyMedia(container, content) {
  return [...container.childNodes].every(node => node === content
    || (node.nodeType === Node.TEXT_NODE && !node.textContent.trim())
    || node.nodeType === Node.COMMENT_NODE
    || (container.matches('figure') && node.nodeName === 'FIGCAPTION'));
}

export function initializeImageViewer(image, dimensions) {
  const media = image.closest('picture') || image;
  const link = media.closest('a');
  if (link && (media.parentElement !== link || !isOnlyMedia(link, media))) return;
  const content = link || media;
  const container = content.parentElement;
  if (!container?.matches('p, figure, div') || !isOnlyMedia(container, content)) return;
  if (image.closest('table, [data-no-media-viewer]')) return;

  function install() {
    if (!image.naturalWidth || !image.naturalHeight) return;
    const alt = image.alt.trim();
    attachViewer(container, content, image,
      dimensions ?? { width: image.naturalWidth, height: image.naturalHeight }, alt ? `图片：${alt}` : '图片');
  }
  if (image.complete) install();
  else image.addEventListener('load', install, { once: true });
}

document.querySelectorAll('.post-content img').forEach(image => initializeImageViewer(image));
