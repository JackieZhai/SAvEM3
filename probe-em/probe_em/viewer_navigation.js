/* Move through the stack without replacing the live Neuroglancer drag state. */
(() => {
  'use strict';
  const match = location.pathname.match(/\/v\/([^/]+)/);
  if (!match) return;
  const url = new URL('probe-em-navigation.json', location.href);
  url.searchParams.set('viewer', match[1]);
  fetch(url, {cache: 'no-store'}).then(response => {
    if (!response.ok) throw new Error('Section navigation configuration is unavailable');
    return response.json();
  }).then(config => {
    if (!config.enabled) return;
    if (!Number.isInteger(config.min_z) || !Number.isInteger(config.max_z) || config.min_z > config.max_z) {
      throw new Error('Invalid section navigation bounds');
    }
    let dragPointer = null;
    let press = null;
    let pickingIds = false;
    document.addEventListener('pointerdown', event => {
      if (event.target instanceof Element && event.target.closest('.neuroglancer-rendered-data-panel')) {
        dragPointer = event.pointerId;
        press = {x:event.clientX, y:event.clientY, dragged:false};
      }
    }, true);
    document.addEventListener('pointermove', event => {
      if (press && event.pointerId === dragPointer &&
          Math.hypot(event.clientX-press.x, event.clientY-press.y) > 3) press.dragged = true;
    }, true);
    // Browsers also emit click after a drag. Suppress only the nucleus action
    // so the normal Neuroglancer pan, rotation, and selection gestures survive.
    document.addEventListener('action:nucleus-click', event => {
      if (pickingIds || press?.dragged || event.detail?.detail > 1) event.stopImmediatePropagation();
    }, true);
    const finishDrag = event => {
      if (event.pointerId === dragPointer) dragPointer = null;
    };
    document.addEventListener('pointerup', finishDrag, true);
    document.addEventListener('pointercancel', finishDrag, true);
    window.addEventListener('blur', () => { dragPointer = null; press = null; });
    const singlePress = new Set(['KeyY', 'KeyC', 'Enter', 'NumpadEnter']);
    if (config.review_controls) {
      // Returning from a toolbar control can leave keyboard focus on the iframe body.
      const focusViewer = () => {
        if (document.activeElement === document.body) {
          document.querySelector('.neuroglancer-viewer')?.focus({preventScroll:true});
        }
      };
      window.addEventListener('focus', focusViewer);
      if (document.hasFocus()) focusViewer();
    }
    if (config.nucleus_controls) {
      singlePress.add('KeyP');
      singlePress.add('KeyU');
      if (parent !== window && document.referrer) {
        // The viewer is shared across tabs. Intercept clicks in just this
        // iframe so the session's center-placement preference stays intact.
        const origin = new URL(document.referrer).origin;
        const send = (type, data = {}) => parent.postMessage({type, ...data}, origin);
        window.addEventListener('message', event => {
          if (event.source !== parent || event.origin !== origin || event.data?.type !== 'nucleus-picking') return;
          pickingIds = event.data.enabled === true;
          document.documentElement.classList.toggle('picking-nucleus-ids', pickingIds);
          send('nucleus-picking-ready', {enabled: pickingIds});
        });
        const pick = () => {
          const viewer = window.viewer;
          const mouse = viewer?.mouseState;
          mouse?.updateUnconditionally();
          const values = mouse?.active ? viewer.layerSelectedValues.toJSON() : {};
          const value = values.nuclei_saved?.value;
          send('nucleus-pick', {
            center: values.nucleus_centers?.annotationId,
            id: Number(value?.value ?? value?.key ?? value ?? 0)
          });
        };
        document.addEventListener('click', event => {
          if (!pickingIds || event.button !== 0 ||
              !event.target.closest('.neuroglancer-rendered-data-panel')) return;
          event.preventDefault();
          event.stopImmediatePropagation();
          if (!press?.dragged && event.detail <= 1) pick();
        }, true);
        document.addEventListener('keydown', event => {
          if (event.isComposing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
              event.target.closest?.('input,textarea,select') || event.target.isContentEditable) return;
          if (event.code !== 'KeyM' && !(pickingIds && event.key === 'Escape')) return;
          event.preventDefault();
          event.stopImmediatePropagation();
          if (event.repeat) return;
          if (event.key === 'Escape') send('nucleus-pick-cancel');
          else pick();
        }, true);
        send('nucleus-picking-ready', {enabled: false});
      }
      // New preview tabs must not move a slice under the user's next click.
      const style = document.createElement('style');
      style.textContent = `
        .neuroglancer-layer-panel {
          flex-wrap:nowrap; overflow-x:scroll; overflow-y:hidden;
          scrollbar-width:thin; overscroll-behavior-x:contain;
        }
        .neuroglancer-layer-panel > * { flex-shrink:0; }
        .picking-nucleus-ids .neuroglancer-rendered-data-panel { cursor:crosshair; }
      `;
      document.head.append(style);
    }
    document.addEventListener('keydown', event => {
      const target = event.target;
      if (!config.review_controls || !event.repeat || event.isComposing || event.altKey ||
          event.ctrlKey || event.metaKey || event.shiftKey ||
          !singlePress.has(event.code)) return;
      if (target instanceof Element && (target.closest('input,textarea,select') || target.isContentEditable)) return;
      // Do not place, undo or confirm multiple nuclei with a held key.
      event.preventDefault();
      event.stopImmediatePropagation();
    }, true);
    document.addEventListener('keydown', event => {
      if (!['KeyD', 'KeyF'].includes(event.code) || event.isComposing ||
          event.altKey || event.ctrlKey || event.metaKey || (event.shiftKey && dragPointer === null)) return;
      const target = event.target;
      if (target instanceof Element && (target.closest('input,textarea,select') || target.isContentEditable)) return;
      const viewer = window.viewer;
      const position = viewer?.navigationState?.position;
      const names = position?.coordinateSpace?.value?.names;
      const axis = names?.indexOf('z');
      if (axis === undefined || axis < 0 || !Number.isFinite(position.value[axis])) return;
      const next = new Float32Array(position.value);
      if (dragPointer !== null && press) press.dragged = true;
      const step = event.code === 'KeyF' ? 1 : -1;
      next[axis] = Math.min(config.max_z, Math.max(config.min_z, Math.floor(next[axis])+step))+.5;
      event.preventDefault();
      event.stopImmediatePropagation();
      position.value = next;
    }, true);
    document.documentElement.dataset.probeEmSectionNavigation = 'ready';
  }).catch(error => console.warn('Using server-side D/F navigation:', error));
})();
