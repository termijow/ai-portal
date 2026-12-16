export interface AffiliatePartnerConfig {
  label: string;
  description: string;
  urlTemplate: string;
  minRecommendedVramGb: number;
}

const envPubId = ((import.meta.env.PUBLIC_ADSENSE_CLIENT as string | undefined) || '').trim();
const configuredPubId = envPubId || 'ca-pub-XXXXXXXXXXXXXXXX';
const hasRealAdsensePubId = /^ca-pub-\d{10,}$/.test(configuredPubId);

export const SITE_CONFIG = {
  brandName: 'AI-Portal',
  shortMark: '',
  tagline: 'Análisis Independiente de IA Local · Benchmarks GGUF, Vals Index V2 y Presets Plug & Play',
  description:
    'Comprende el panorama de la IA local para elegir el mejor modelo open-weights GGUF, cuantizador y configuración GPU hasta 32 GB: Vals Local Index V2 (42 pruebas), KL-Divergence, tok/s y consumo real de VRAM.',
  keywords:
    'benchmarks ia local, mejores modelos gguf, cuantizacion gguf, kl divergence, vram 8gb llm, vals local index, llama.cpp presets, qwen, gemma, liquid ai, nemotron, laguna',
  siteUrl: (import.meta.env.SITE_URL as string | undefined) || 'https://ai-portal.prismabitetesting.xyz',
  contactEmail: 'contact@prismabitetesting.xyz',
  githubRepoUrl: 'https://github.com/termijow/ai-portal',
  colabNotebookPath: 'runner/quant_benchmark.ipynb',
  ads: {
    // Auto-activa AdSense cuando defines PUBLIC_ADSENSE_CLIENT (o reemplazas ca-pub-XXXXXXXXXXXXXXXX por tu ID real)
    enabled: hasRealAdsensePubId,
    // Oculta banners de texto placeholder en producción para cumplir políticas de Google AdSense
    showPlaceholderPreview: false,
    provider: 'adsense' as 'adsense' | 'carbon',
    adsensePublisherId: configuredPubId,
    slots: {
      topLeaderboard: ((import.meta.env.PUBLIC_ADSENSE_SLOT_TOP as string | undefined) || '1111111111').trim(),
      modelMidBanner: ((import.meta.env.PUBLIC_ADSENSE_SLOT_MID as string | undefined) || '2222222222').trim(),
      gpuSidebar: ((import.meta.env.PUBLIC_ADSENSE_SLOT_SIDEBAR as string | undefined) || '3333333333').trim(),
    },
  },
  affiliates: {
    runpod: {
      label: 'Lanzar en RunPod GPU',
      description: 'RTX 4090 / L4 / A100 bajo demanda cuando excede tu VRAM local',
      urlTemplate: 'https://www.runpod.io/console/deploy?ref=YOUR_RUNPOD_REF',
      minRecommendedVramGb: 16,
    } satisfies AffiliatePartnerConfig,
    vastai: {
      label: 'Alquilar en Vast.ai',
      description: 'Instancias spot baratas con CUDA + llama.cpp preconfigurado',
      urlTemplate: 'https://cloud.vast.ai/?ref_id=YOUR_VAST_REF',
      minRecommendedVramGb: 16,
    } satisfies AffiliatePartnerConfig,
  },
};
