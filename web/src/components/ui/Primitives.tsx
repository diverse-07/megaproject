import { useEffect, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { X } from 'lucide-react';

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'danger' | 'ghost';
  size?: 'sm' | 'md';
}

/**
 * Accessible Button primitive following shadcn-ui/ui structural conventions (MIT).
 */
export function Button({
  variant = 'secondary',
  size = 'md',
  className = '',
  type = 'button',
  ...props
}: ButtonProps) {
  const variantClass =
    variant === 'primary'
      ? 'sb-btn-primary'
      : variant === 'danger'
        ? 'sb-btn-danger'
        : variant === 'ghost'
          ? 'sb-icon-btn'
          : 'sb-btn-secondary';

  const sizeClass = size === 'sm' ? 'sb-btn-sm' : '';
  return (
    <button
      type={type}
      className={`${variantClass} ${sizeClass} ${className}`.trim()}
      {...props}
    />
  );
}

interface BadgeProps {
  tone?: 'isl' | 'asl' | 'custom' | 'neutral' | 'warn';
  children: ReactNode;
  className?: string;
}

export function Badge({ tone = 'neutral', children, className = '' }: BadgeProps) {
  const toneClass =
    tone === 'asl'
      ? 'is-asl'
      : tone === 'custom'
        ? 'is-custom'
        : tone === 'warn'
          ? 'is-warn'
          : tone === 'neutral'
            ? 'is-neutral'
            : '';

  return <span className={`sb-token-lang ${toneClass} ${className}`.trim()}>{children}</span>;
}

interface DialogProps {
  open: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
  wide?: boolean;
}

/**
 * Accessible modal Dialog with backdrop dismissal and Escape handling.
 */
export function ModalDialog({ open, onClose, title, children, wide = false }: DialogProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="sb-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className={wide ? 'sb-modal-card sb-modal-wide' : 'sb-modal-card'}>
        <div className="sb-card-header">
          <div className="sb-card-title" style={{ fontSize: '1.08rem' }}>
            {title}
          </div>
          <button type="button" className="sb-btn-secondary" onClick={onClose} aria-label={`Close ${title}`}>
            <X size={15} />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}
