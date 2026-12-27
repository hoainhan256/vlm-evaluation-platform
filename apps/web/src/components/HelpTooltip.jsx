import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { UiIcon } from './UiIcon.jsx';

const VIEWPORT_PAD = 12;
const GAP = 8;

export function HelpTooltip({
  label,
  title,
  summary,
  options = [],
  tip,
  tone = 'light',
}) {
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [coords, setCoords] = useState(null);
  const triggerRef = useRef(null);
  const popoverRef = useRef(null);
  const closeTimer = useRef(null);
  const id = useId();

  const clearTimer = useCallback(() => {
    if (closeTimer.current) {
      window.clearTimeout(closeTimer.current);
      closeTimer.current = null;
    }
  }, []);

  const scheduleClose = useCallback(() => {
    clearTimer();
    closeTimer.current = window.setTimeout(() => {
      setPinned(false);
      setOpen(false);
    }, 140);
  }, [clearTimer]);

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const popoverWidth = popoverRef.current?.offsetWidth || Math.min(360, window.innerWidth - VIEWPORT_PAD * 2);
    const popoverHeight = popoverRef.current?.offsetHeight || 180;
    const maxLeft = Math.max(VIEWPORT_PAD, window.innerWidth - popoverWidth - VIEWPORT_PAD);
    const desiredLeft = rect.left + rect.width / 2 - popoverWidth / 2;
    const left = Math.min(Math.max(VIEWPORT_PAD, desiredLeft), maxLeft);
    const spaceBelow = window.innerHeight - rect.bottom - VIEWPORT_PAD;
    const spaceAbove = rect.top - VIEWPORT_PAD;
    const placeAbove = spaceBelow < popoverHeight + GAP && spaceAbove > spaceBelow;
    const top = placeAbove
      ? Math.max(VIEWPORT_PAD, rect.top - popoverHeight - GAP)
      : Math.min(window.innerHeight - popoverHeight - VIEWPORT_PAD, rect.bottom + GAP);
    setCoords({ left, top, placeAbove });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
    const raf = window.requestAnimationFrame(updatePosition);
    return () => window.cancelAnimationFrame(raf);
  }, [open, updatePosition]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event) => {
      if (event.key === 'Escape') {
        clearTimer();
        setPinned(false);
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    const onPointerDown = (event) => {
      if (
        triggerRef.current?.contains(event.target)
        || popoverRef.current?.contains(event.target)
      ) return;
      clearTimer();
      setPinned(false);
      setOpen(false);
    };
    const onRelayout = () => updatePosition();
    window.addEventListener('keydown', onKeyDown);
    document.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('resize', onRelayout);
    window.addEventListener('scroll', onRelayout, true);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('resize', onRelayout);
      window.removeEventListener('scroll', onRelayout, true);
    };
  }, [open, clearTimer, updatePosition]);

  useEffect(() => () => clearTimer(), [clearTimer]);

  function handleEnter() {
    clearTimer();
    setOpen(true);
  }

  function handleLeave() {
    if (!pinned) scheduleClose();
  }

  function handleClick(event) {
    event.preventDefault();
    event.stopPropagation();
    clearTimer();
    setPinned((current) => {
      const next = !current;
      setOpen(next);
      return next;
    });
  }

  return (
    <span
      className="help-tip"
      onMouseEnter={handleEnter}
      onMouseLeave={handleLeave}
    >
      <button
        ref={triggerRef}
        type="button"
        className={`help-tip-trigger${tone === 'dark' ? ' is-dark' : ''}${open ? ' is-open' : ''}`}
        aria-label={`Hướng dẫn chọn: ${label || title}`}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={handleClick}
        onFocus={handleEnter}
        onBlur={(event) => {
          if (!pinned && !popoverRef.current?.contains(event.relatedTarget)) {
            scheduleClose();
          }
        }}
      >
        <UiIcon name="info" size={16} />
      </button>
      {open && typeof document !== 'undefined' && createPortal(
        <div
          ref={popoverRef}
          id={id}
          role="tooltip"
          className={`help-tip-popover${coords?.placeAbove ? ' is-above' : ''}`}
          style={coords ? { left: `${coords.left}px`, top: `${coords.top}px` } : { left: '-9999px', top: '-9999px' }}
          onMouseEnter={handleEnter}
          onMouseLeave={handleLeave}
        >
          {title && <strong className="help-tip-title">{title}</strong>}
          {summary && <p className="help-tip-summary">{summary}</p>}
          {options.length > 0 && (
            <ul className="help-tip-list">
              {options.map((item) => (
                <li key={item.name}>
                  <span className="help-tip-option-head">
                    <strong>{item.name}</strong>
                    {item.tag && <span className="help-tip-tag">{item.tag}</span>}
                  </span>
                  <span className="help-tip-when">{item.when}</span>
                </li>
              ))}
            </ul>
          )}
          {tip && <p className="help-tip-footnote">{tip}</p>}
        </div>,
        document.body,
      )}
    </span>
  );
}
