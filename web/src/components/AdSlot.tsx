import { useEffect, useRef } from 'react';
import { SITE_CONFIG } from '../config/site.config';

declare global {
  interface Window {
    adsbygoogle?: Array<Record<string, unknown>>;
  }
}

interface AdSlotProps {
  slotKey: keyof typeof SITE_CONFIG.ads.slots;
  label?: string;
  format?: 'banner' | 'rectangle' | 'sidebar';
}

export function AdSlot({ slotKey, label = 'Espacio Publicitario / Patrocinio', format = 'banner' }: AdSlotProps) {
  const { ads } = SITE_CONFIG;
  const pushedRef = useRef(false);
  const slotId = ads.slots[slotKey];
  const hasRealSlot = /^\d{6,}$/.test(slotId) && !/^([0-9])\1{6,}$/.test(slotId);
  const canRenderSlot = ads.enabled && /^ca-pub-\d{10,}$/.test(ads.adsensePublisherId) && hasRealSlot;
  const minHeight = format === 'sidebar' ? 'min-h-[250px]' : format === 'rectangle' ? 'min-h-[160px]' : 'min-h-[100px]';

  useEffect(() => {
    if (!canRenderSlot || pushedRef.current) return;
    pushedRef.current = true;
    try {
      (window.adsbygoogle = window.adsbygoogle || []).push({});
    } catch {
      // AdSense script blocked by extension or still loading
    }
  }, [canRenderSlot]);

  if (canRenderSlot) {
    return (
      <aside aria-label={label} className="chamfer-card-frame my-6 w-full overflow-hidden">
        <div className={`chamfer-card-inner flex w-full flex-col items-center justify-center p-2 ${minHeight}`}>
          <span className="mb-1 font-mono-tech text-[9px] uppercase tracking-wider text-slate-400 dark:text-zinc-500">
            Publicidad
          </span>
          <ins
            className="adsbygoogle block w-full"
            style={{ display: 'block', minHeight: format === 'sidebar' ? 230 : format === 'rectangle' ? 140 : 90 }}
            data-ad-client={ads.adsensePublisherId}
            data-ad-slot={slotId}
            data-ad-format="auto"
            data-full-width-responsive="true"
          />
        </div>
      </aside>
    );
  }

  if (!ads.showPlaceholderPreview) {
    return null;
  }

  return (
    <aside aria-label={label} className="chamfer-panel-frame my-6">
      <div className={`chamfer-panel-inner flex flex-col items-center justify-center px-5 py-4 text-center ${minHeight}`}>
        <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
          Espacio Patrocinado // {slotKey}
        </span>
        <p className="mt-1.5 text-xs text-slate-600 dark:text-zinc-400">
          Configura <code className="font-mono-tech text-slate-900 dark:text-zinc-200">PUBLIC_ADSENSE_CLIENT</code> y slots reales en{' '}
          <code className="font-mono-tech text-red-600 dark:text-red-300">src/config/site.config.ts</code>.
        </p>
      </div>
    </aside>
  );
}
