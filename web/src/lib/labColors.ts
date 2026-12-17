export interface LabColorProfile {
  id: string;
  label: string;
  hex: string;
  /** Softer shade used for partial / in-progress benchmarks */
  lightHex: string;
}

const LAB_PROFILES: LabColorProfile[] = [
  { id: 'qwen', label: 'Qwen (Alibaba)', hex: '#6336E7', lightHex: '#C4B5FD' },
  { id: 'google', label: 'Google DeepMind', hex: '#4285F4', lightHex: '#93C5FD' },
  { id: 'nvidia', label: 'NVIDIA', hex: '#76B900', lightHex: '#BEF264' },
  { id: 'liquid', label: 'Liquid AI', hex: '#A855F7', lightHex: '#E9D5FF' },
  { id: 'openbmb', label: 'OpenBMB', hex: '#06B6D4', lightHex: '#A5F3FC' },
  { id: 'ibm', label: 'IBM Granite', hex: '#0F62FE', lightHex: '#93C5FD' },
  { id: 'inclusionai', label: 'InclusionAI (Ant)', hex: '#0284C7', lightHex: '#7DD3FC' },
  { id: 'ifm', label: 'IFM / K2', hex: '#2450D6', lightHex: '#A5B4FC' },
  { id: 'prismml', label: 'PrismML', hex: '#DB2777', lightHex: '#F9A8D4' },
  { id: 'ornith', label: 'Ornith AI', hex: '#EA580C', lightHex: '#FDBA74' },
  { id: 'thinkingmachines', label: 'Thinking Machines', hex: '#D97706', lightHex: '#FCD34D' },
  { id: 'zyphra', label: 'Zyphra', hex: '#0F766E', lightHex: '#5EEAD4' },
  { id: 'poolside', label: 'Poolside AI', hex: '#059669', lightHex: '#6EE7B7' },
  { id: 'nanbeige', label: 'Nanbeige', hex: '#DC2626', lightHex: '#FCA5A5' },
  { id: 'anthropic', label: 'Anthropic', hex: '#D97757', lightHex: '#FDBA74' },
  { id: 'openai', label: 'OpenAI', hex: '#10A37F', lightHex: '#6EE7B7' },
  { id: 'deepseek', label: 'DeepSeek', hex: '#4D6BFE', lightHex: '#A5B4FC' },
  { id: 'meta', label: 'Meta Llama', hex: '#0668E1', lightHex: '#93C5FD' },
  { id: 'mistral', label: 'Mistral AI', hex: '#FA520F', lightHex: '#FDBA74' },
  { id: 'xai', label: 'xAI', hex: '#3F3F46', lightHex: '#A1A1AA' },
  { id: 'sabi', label: 'Sabi (sabicap)', hex: '#0D9488', lightHex: '#5EEAD4' },
];

const DEFAULT_LAB: LabColorProfile = {
  id: 'community',
  label: 'Community / Open',
  hex: '#475569',
  lightHex: '#CBD5E1',
};

/** Resolve characteristic brand color profile for a model creator/repo/name. */
export function resolveLabProfile(creator?: string, name?: string, hfBaseRepo?: string): LabColorProfile {
  const hay = `${creator || ''} ${hfBaseRepo || ''} ${name || ''}`.toLowerCase();

  if (hay.includes('sabi') || hay.includes('noema')) return LAB_PROFILES[20];
  if (hay.includes('nanbeige')) return LAB_PROFILES[13];
  if (hay.includes('zyphra') || hay.includes('zaya')) return LAB_PROFILES[11];
  if (hay.includes('poolside') || hay.includes('laguna')) return LAB_PROFILES[12];
  if (hay.includes('prism') || hay.includes('bonsai')) return LAB_PROFILES[8];
  if (hay.includes('qwen') || hay.includes('alibaba')) return LAB_PROFILES[0];
  if (hay.includes('google') || hay.includes('deepmind') || hay.includes('gemma')) return LAB_PROFILES[1];
  if (hay.includes('nvidia') || hay.includes('nemotron')) return LAB_PROFILES[2];
  if (hay.includes('liquid') || hay.includes('lfm')) return LAB_PROFILES[3];
  if (hay.includes('openbmb') || hay.includes('minicpm')) return LAB_PROFILES[4];
  if (hay.includes('ibm') || hay.includes('granite')) return LAB_PROFILES[5];
  if (hay.includes('inclusion') || hay.includes('ling')) return LAB_PROFILES[6];
  if (hay.includes('ifm') || hay.includes('horizon') || hay.includes('llm360')) return LAB_PROFILES[7];
  if (hay.includes('ornith') || hay.includes('deepreinforce')) return LAB_PROFILES[9];
  if (hay.includes('thinking') || hay.includes('inkling')) return LAB_PROFILES[10];
  if (hay.includes('anthropic') || hay.includes('claude')) return LAB_PROFILES[14];
  if (hay.includes('openai') || hay.includes('gpt')) return LAB_PROFILES[15];
  if (hay.includes('deepseek')) return LAB_PROFILES[16];
  if (hay.includes('meta') || hay.includes('llama')) return LAB_PROFILES[17];
  if (hay.includes('mistral') || hay.includes('ministral')) return LAB_PROFILES[18];
  if (hay.includes('xai') || hay.includes('grok')) return LAB_PROFILES[19];

  return DEFAULT_LAB;
}

export interface QuantProgressInfo {
  completed: number;
  total: number;
  isPartial: boolean;
}

/** Determine whether a quant run has completed all expected suite evaluations. */
export function resolveQuantProgress(
  measurementSource: string,
  quant: {
    eval_tasks_detail?: Array<{ id?: string; error?: string }>;
    eval_tasks_completed?: number;
    eval_tasks_total?: number;
    is_partial?: boolean;
  },
  fallbackTotal = 42,
): QuantProgressInfo {
  const total = quant.eval_tasks_total ?? fallbackTotal;
  const completed =
    typeof quant.eval_tasks_completed === 'number'
      ? quant.eval_tasks_completed
      : (quant.eval_tasks_detail || []).filter((t) => {
          if (!t?.id) return false;
          const err = (t.error || '').trim();
          return !err || err.startsWith('UNCLOSED_THINK') || err.startsWith('REPEAT_LOOP');
        }).length;
  const isPartial =
    typeof quant.is_partial === 'boolean'
      ? quant.is_partial
      : measurementSource !== 'seed_demo_calibrated' && completed < total;

  return { completed, total, isPartial };
}

