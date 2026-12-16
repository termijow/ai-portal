import { SITE_CONFIG } from '../config/site.config';

interface AdSlotProps {
  slotKey: keyof typeof SITE_CONFIG.ads.slots;
  label?: string;
  format?: 'banner' | 'rectangle' | 'sidebar';
}

export function AdSlot({ slotKey, label = 'Espacio Publicitario / Patrocinio', format = 'banner' }: AdSlotProps) {
  const { ads } = SITE_CONFIG;
  const minHeight = format === 'sidebar' ? 'min-h-[250px]' : format === 'rectangle' ? 'min-h-[160px]' : 'min-h-[96px]';

  if (ads.enabled) {
    return (
      <div
        className={`my-6 flex w-full items-center justify-center rounded-xl border border-slate-200 bg-white p-3 dark:border-zinc-800 dark:bg-[#111114] ${minHeight}`}
      >
        <ins
          className="adsbygoogle block w-full"
          style={{ display: 'block' }}
          data-ad-client={ads.adsensePublisherId}
          data-ad-slot={ads.slots[slotKey]}
          data-ad-format="auto"
          data-full-width-responsive="true"
        />
      </div>
    );
  }

  if (!ads.showPlaceholderPreview) {
    return null;
  }

  return (
    <aside
      aria-label={label}
      className={`my-6 flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white px-5 py-4 text-center dark:border-zinc-800 dark:bg-[#111114] ${minHeight}`}
    >
      <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
        Espacio Patrocinado // {slotKey}
      </span>
      <p className="mt-1.5 text-xs text-slate-600 dark:text-zinc-400">
        Activa tu <code className="font-mono-tech text-slate-900 dark:text-zinc-200">ca-pub-...</code> en{' '}
        <code className="font-mono-tech text-red-600 dark:text-red-300">src/config/site.config.ts</code> para monetizar sin degradar CLS.
      </p>
    </aside>
  );
}
