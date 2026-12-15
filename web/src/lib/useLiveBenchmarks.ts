import { useEffect, useState } from 'react';
import type { GeneratedDataset, ModelRecord } from './types';

export function useLiveModels(initialModels: ModelRecord[]): {
  models: ModelRecord[];
  isLive: boolean;
  generatedAt: string | null;
  summary: GeneratedDataset['summary'] | null;
} {
  const [models, setModels] = useState<ModelRecord[]>(initialModels);
  const [isLive, setIsLive] = useState(false);
  const [generatedAt, setGeneratedAt] = useState<string | null>(null);
  const [summary, setSummary] = useState<GeneratedDataset['summary'] | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/benchmarks', { cache: 'no-store' })
      .then((res) => (res.ok ? res.json() : null))
      .then((data: GeneratedDataset | null) => {
        if (!active || !data || !Array.isArray(data.models)) return;
        setModels(data.models);
        setGeneratedAt(data.generated_at || null);
        setSummary(data.summary || null);
        setIsLive(true);
      })
      .catch(() => {
        // Fallback silently on pure static build preview
      });
    return () => {
      active = false;
    };
  }, []);

  return { models, isLive, generatedAt, summary };
}
