export interface AffiliatePartnerConfig {
  label: string;
  description: string;
  urlTemplate: string;
  minRecommendedVramGb: number;
}

export const SITE_CONFIG = {
  brandName: 'AI-Portal',
  shortMark: 'QUANT // LAB',
  tagline: 'Hugging Face GGUF Quantization Benchmarks, KL-Divergence Analysis & Plug-and-Play Presets',
  description:
    'Independent CUDA quantization benchmarks for Hugging Face open-weights models: speed (tok/s), KL-Divergence quality retention, real VRAM usage, and exact one-click ai-cli & llama.cpp configs.',
  siteUrl: (import.meta.env.SITE_URL as string | undefined) || 'https://ai-portal.prismabitetesting.xyz',
  contactEmail: 'contact@prismabitetesting.xyz',
  githubRepoUrl: 'https://github.com/termijow/ai-portal',
  colabNotebookPath: 'runner/quant_benchmark.ipynb',
  ads: {
    // Flip to true after adding your real Google AdSense publisher ID and verifying domain ownership
    enabled: false,
    showPlaceholderPreview: true,
    provider: 'adsense' as 'adsense' | 'carbon',
    adsensePublisherId: 'ca-pub-XXXXXXXXXXXXXXXX',
    slots: {
      topLeaderboard: '1111111111',
      modelMidBanner: '2222222222',
      gpuSidebar: '3333333333',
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
