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
    if (parent !== window && document.referrer) {
      const origin = new URL(document.referrer).origin;
      window.addEventListener('message', event => {
        if (event.source !== parent || event.origin !== origin || event.data?.type !== 'read-position') return;
        const position = window.viewer?.navigationState?.position?.value;
        const port = event.ports[0];
        if (!port) return;
        port.postMessage(position?.length === 3 && position.every(Number.isFinite) ? Array.from(position) : null);
        port.close();
      });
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
    }
    if (config.neuron_controls && parent !== window && document.referrer) {
      const origin = new URL(document.referrer).origin;
      const send = (type, data = {}) => parent.postMessage({type, ...data}, origin);
      let modes = {}, gesture, pointer;
      const outline = document.createElement('div');
      outline.style.cssText = 'position:fixed;pointer-events:none;z-index:10000;box-sizing:border-box;' +
        'border:1.5px solid #65f8ce;background:#41ffbd19;box-shadow:0 0 0 1px #0008;';
      const reset = () => { gesture = null; outline.remove(); };
      window.addEventListener('message', event => {
        if (event.source !== parent || event.origin !== origin || event.data?.type !== 'neuron-modes') return;
        const next = event.data;
        if (['point','box','auto','aligned'].some(key => next[key] !== modes[key])) reset();
        modes = next;
        document.documentElement.classList.toggle('drawing-neuron-box', modes.box);
      });
      // Use the XY panel's actual inverse view matrix. Picked annotations or
      // selected meshes can snap mouseState.position to a different section.
      function projection(panel) {
        const el = panel.element, rect = el.getBoundingClientRect();
        const p = panel.sliceView.projectionParameters.value;
        if (!p || Math.abs(p.viewportNormalInGlobalCoordinates[2]) < .99999 ||
            !el.clientWidth || !el.clientHeight || !p.width || !p.height) return;
        // A previous prediction may replace the panel DOM during this drag.
        // Keep every corner in the frame that the user started drawing on.
        const cx = rect.left+el.clientLeft+el.clientWidth/2, cy = rect.top+el.clientTop+el.clientHeight/2;
        const sx = p.width/el.clientWidth, sy = p.height/el.clientHeight;
        const m = Array.from(p.invViewMatrix), z = Math.floor(p.globalPosition[2]);
        if (!m.every(Number.isFinite) || !Number.isFinite(z)) return;
        return (clientX,clientY) => {
          const dx = (clientX-cx)*sx, dy = (clientY-cy)*sy;
          return [m[12]+dx*m[0]+dy*m[4], m[13]+dx*m[1]+dy*m[5], z];
        };
      }
      const plain = e => !e.altKey && !e.shiftKey && !e.ctrlKey && !e.metaKey;
      const xyPanel = el => Array.from(window.viewer?.display.panels ?? [])
        .find(p => p.element === el?.closest?.('.neuroglancer-rendered-data-panel') && p.sliceView);
      const remember = e => { pointer = {x:e.clientX, y:e.clientY}; };
      document.addEventListener('pointermove', remember, true);
      document.addEventListener('pointerleave', () => { pointer = null; });
      document.addEventListener('pointerdown', e => {
        remember(e);
        reset();
        if (!(modes.point || modes.box) || !plain(e) || e.button !== 0 || !e.isPrimary) return;
        const el = e.target.closest?.('.neuroglancer-rendered-data-panel');
        if (!el || e.target.closest('button,input,textarea,select,a,[contenteditable=true]')) return;
        const panel = xyPanel(el);
        const project = panel && projection(panel);
        if (!project) return;
        gesture = {project, start:project(e.clientX,e.clientY), x:e.clientX, y:e.clientY, id:e.pointerId};
        if (modes.box) {
          e.preventDefault();
          e.stopImmediatePropagation();
          el.setPointerCapture(e.pointerId);
          el.focus({preventScroll:true});
        }
      }, true);
      document.addEventListener('pointermove', e => {
        if (!modes.box || !gesture || gesture.id !== e.pointerId || !press?.dragged) return;
        const {x,y} = gesture;
        outline.style.left = Math.min(e.clientX,x)+'px';
        outline.style.top = Math.min(e.clientY,y)+'px';
        outline.style.width = Math.abs(e.clientX-x)+'px';
        outline.style.height = Math.abs(e.clientY-y)+'px';
        if (!outline.isConnected) document.body.append(outline);
      }, true);
      document.addEventListener('pointerup', e => {
        remember(e);
        if (!gesture || gesture.id !== e.pointerId) return;
        const {project,start,x,y} = gesture;
        reset();
        if (!plain(e) || e.button !== 0) return;
        if (Math.floor(window.viewer.navigationState.position.value[2]) !== start[2]) return;
        const end = project(e.clientX, e.clientY);
        const common = {aligned:modes.aligned, auto:modes.auto};
        if (press?.dragged || Math.hypot(e.clientX-x,e.clientY-y) > 3) {
          if (!modes.box || Math.min(Math.abs(e.clientX-x),Math.abs(e.clientY-y)) < 2) return;
          const corners = [start, end, project(x, e.clientY), project(e.clientX, y)];
          const xs = corners.map(p => p[0]), ys = corners.map(p => p[1]);
          send('neuron-prompt', {...common, kind:'box',
            coordinates:[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys),start[2]]});
        } else if (modes.point) {
          send('neuron-prompt', {...common, kind:'point', coordinates:start});
        }
      }, true);
      document.addEventListener('pointercancel', reset, true);
      window.addEventListener('blur', () => { reset(); pointer = null; });
      document.addEventListener('keydown', e => {
        if (e.key === 'Escape' || e.code === 'KeyR' || e.code === 'KeyD' || e.code === 'KeyF') reset();
        if (!pointer || !plain(e) || e.isComposing || e.target.isContentEditable ||
            e.target.closest?.('input,textarea,select') || !['KeyP','KeyN'].includes(e.code)) return;
        // A new layer can temporarily move focus to the body and invalidate
        // picking. Read the actual cursor and serialize P/N with click gestures.
        const panel = xyPanel(document.elementFromPoint(pointer.x, pointer.y));
        const project = panel && projection(panel);
        const coordinates = project && project(pointer.x, pointer.y);
        if (!coordinates || typeof modes.aligned !== 'boolean') return;
        e.preventDefault();
        e.stopImmediatePropagation();
        if (e.repeat || gesture) return;
        panel.element.focus({preventScroll:true});
        send('neuron-prompt', {aligned:modes.aligned, auto:false, kind:'point',
                               label:e.code === 'KeyP' ? 1 : 0, coordinates});
      }, true);
      send('neuron-ready');
    }
    if (config.neuron_controls || config.nucleus_controls) {
      // New preview tabs must not move a slice under the user's next click.
      const style = document.createElement('style');
      style.textContent = `
        .neuroglancer-layer-panel {
          flex-wrap:nowrap; overflow-x:scroll; overflow-y:hidden;
          scrollbar-width:thin; overscroll-behavior-x:contain;
        }
        .neuroglancer-layer-panel > * { flex-shrink:0; }
        .picking-nucleus-ids .neuroglancer-rendered-data-panel,
        .drawing-neuron-box .neuroglancer-rendered-data-panel { cursor:crosshair; }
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
