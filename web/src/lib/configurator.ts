import type { ModelArchitecture, ModelRecord, QuantEntry } from './types';

export type HardwareBackend = 'CUDA' | 'VULKAN' | 'ROCM' | 'CPU';
export type KvCacheType = 'f16' | 'q8_0' | 'q4_0';

const KV_BYTES_PER_ELEM: Record<string, number> = {
  f16: 2.0,
  q8_0: 1.0625,
  q4_0: 0.5625,
};

export interface VramEstimateResult {
  weightsMib: number;
  kvMib: number;
  computeMib: number;
  totalMib: number;
  totalGb: number;
  usableVramMib: number;
  usagePct: number;
  recommendedNgl: number;
  offloadStatus: 'full_gpu' | 'hybrid_gpu_ram' | 'cpu_only';
  needsCloudUpgrade: boolean;
}

export function estimateKvMib(
  arch: ModelArchitecture,
  ctxSize: number,
  cacheK: KvCacheType,
  cacheV: KvCacheType
): number {
  const kBytes = KV_BYTES_PER_ELEM[cacheK] ?? 1.0625;
  const vBytes = KV_BYTES_PER_ELEM[cacheV] ?? 1.0625;
  const perTokenElems = arch.num_layers * arch.num_kv_heads * arch.head_dim;
  return Math.round(((ctxSize * perTokenElems * (kBytes + vBytes)) / (1024 * 1024)) * 10) / 10;
}

export function estimateComputeMib(arch: ModelArchitecture, ctxSize: number): number {
  const base = 180 + arch.params_b * 18;
  const scale = (ctxSize / 8192) * (arch.params_b <= 10 ? 120 : 240);
  return Math.round(Math.min(1800, base + scale) * 10) / 10;
}

export function computeVramAndOffload(
  model: ModelRecord,
  quant: QuantEntry,
  targetVramGb: number,
  ctxSize: number,
  cacheK: KvCacheType,
  cacheV: KvCacheType,
  backend: HardwareBackend
): VramEstimateResult {
  const weightsMib = quant.vram_weights_mib > 0 ? quant.vram_weights_mib : Math.round(quant.file_size_gb * 1024 * 1.03);
  const kvMib = estimateKvMib(model.architecture, ctxSize, cacheK, cacheV);
  const computeMib = estimateComputeMib(model.architecture, ctxSize);
  const totalMib = Math.round((weightsMib + kvMib + computeMib) * 10) / 10;
  const totalGb = Math.round((totalMib / 1024) * 100) / 100;

  if (backend === 'CPU') {
    return {
      weightsMib,
      kvMib,
      computeMib,
      totalMib,
      totalGb,
      usableVramMib: 0,
      usagePct: 100,
      recommendedNgl: 0,
      offloadStatus: 'cpu_only',
      needsCloudUpgrade: quant.file_size_gb > 12,
    };
  }

  const usableVramMib = targetVramGb * 1024 * 0.92;
  const usagePct = Math.min(200, Math.round((totalMib / Math.max(1, usableVramMib)) * 100));

  if (totalMib <= usableVramMib) {
    return {
      weightsMib,
      kvMib,
      computeMib,
      totalMib,
      totalGb,
      usableVramMib,
      usagePct,
      recommendedNgl: 99,
      offloadStatus: 'full_gpu',
      needsCloudUpgrade: false,
    };
  }

  const availableWeights = usableVramMib - kvMib - computeMib;
  if (availableWeights <= 256) {
    return {
      weightsMib,
      kvMib,
      computeMib,
      totalMib,
      totalGb,
      usableVramMib,
      usagePct,
      recommendedNgl: 0,
      offloadStatus: 'cpu_only',
      needsCloudUpgrade: true,
    };
  }

  const ratio = Math.max(0, Math.min(1, availableWeights / Math.max(1, weightsMib)));
  const recommendedNgl = Math.max(1, Math.min(model.architecture.num_layers, Math.floor(ratio * model.architecture.num_layers)));
  return {
    weightsMib,
    kvMib,
    computeMib,
    totalMib,
    totalGb,
    usableVramMib,
    usagePct,
    recommendedNgl,
    offloadStatus: 'hybrid_gpu_ram',
    needsCloudUpgrade: ratio < 0.65,
  };
}

export function buildLiveConfigs(
  model: ModelRecord,
  quant: QuantEntry,
  targetVramGb: number,
  ctxSize: number,
  cacheK: KvCacheType,
  cacheV: KvCacheType,
  backend: HardwareBackend,
  siteOrigin: string
) {
  const estimate = computeVramAndOffload(model, quant, targetVramGb, ctxSize, cacheK, cacheV, backend);
  const rc = quant.runtime_config;
  const fitVal = estimate.offloadStatus === 'hybrid_gpu_ram' ? 'on' : rc.fit || 'off';
  const maxTokens = Math.min(rc.max_tokens || 8192, ctxSize);
  const backendFlag =
    backend === 'CUDA'
      ? '--device CUDA0'
      : backend === 'VULKAN'
      ? '--device Vulkan0'
      : backend === 'ROCM'
      ? '--device HIP0'
      : '';

  const confText = [
    `# AI-Portal Plug-and-Play Preset (${model.measurement_source})`,
    `# Hardware perfilado: ${targetVramGb}GB (${backend}) -> ${estimate.offloadStatus}`,
    `AI_PRESET_NAME="${model.name} ${quant.quant_name} (${Math.round(ctxSize / 1024)}K ${backend})"`,
    `AI_PRESET_DESC="Config calibrada: ${cacheK}/${cacheV} KV, ngl=${estimate.recommendedNgl}, ctx=${ctxSize}"`,
    `AI_ESTIMATED_TOKS="~${Math.round(quant.tg128_tps)} tok/s (ref ${quant.gpu_measured})"`,
    `MODEL_FILE="${quant.gguf_file}"`,
    `MODEL_REPO="${quant.hf_repo}"`,
    `AI_HARDWARE_MODE="${backend}"`,
    `AI_GPU_LAYERS=${estimate.recommendedNgl}`,
    `AI_CTX_SIZE=${ctxSize}`,
    `AI_BATCH_SIZE=${rc.batch_size}`,
    `AI_UBATCH_SIZE=${rc.ubatch_size}`,
    `AI_CACHE_TYPE_K=${cacheK}`,
    `AI_CACHE_TYPE_V=${cacheV}`,
    `AI_REASONING=${rc.reasoning}`,
    `AI_THINKING_LEVEL=${rc.thinking_level}`,
    `AI_MAX_TOKENS=${maxTokens}`,
    `AI_TEMPERATURE=${rc.temperature}`,
    `AI_TOP_P=${rc.top_p}`,
    `AI_TOP_K=${rc.top_k}`,
    `AI_MIN_P=${rc.min_p}`,
    `AI_PRESENCE_PENALTY=${rc.presence_penalty}`,
    `AI_MTP=${rc.mtp}`,
    `AI_SPEC_TYPE=${rc.spec_type}`,
    `AI_FIT="${fitVal}"`,
    rc.override_tensor ? `AI_OVERRIDE_TENSOR="${rc.override_tensor}"` : null,
  ]
    .filter(Boolean)
    .join('\n');

  const llamaArgs = [
    `llama-server -m "${quant.gguf_file}"`,
    `--host 0.0.0.0 --port 1234`,
    backendFlag || null,
    `-ngl ${estimate.recommendedNgl}`,
    `-c ${ctxSize}`,
    `-b ${rc.batch_size} -ub ${rc.ubatch_size}`,
    `-ctk ${cacheK} -ctv ${cacheV}`,
    `--flash-attn ${rc.flash_attn || 'auto'}`,
    `--jinja --context-shift`,
    `--temp ${rc.temperature} --top-p ${rc.top_p} --top-k ${rc.top_k} --min-p ${rc.min_p}`,
    rc.presence_penalty ? `--presence-penalty ${rc.presence_penalty}` : null,
    `--fit ${fitVal}`,
    rc.reasoning === 'off' ? '--reasoning off --reasoning-budget 0' : '--reasoning on',
    rc.override_tensor ? `-ot "${rc.override_tensor}"` : null,
  ]
    .filter(Boolean)
    .join(' \\\n  ');

  const jsonConfig = JSON.stringify(
    {
      schema_version: '1.0',
      model: model.name,
      hf_repo: quant.hf_repo,
      gguf_file: quant.gguf_file,
      hf_resolve_url: quant.hf_resolve_url,
      quant_name: quant.quant_name,
      hardware_profile: { target_vram_gb: targetVramGb, backend },
      vram_estimate_mib: {
        weights: estimate.weightsMib,
        kv_cache: estimate.kvMib,
        compute: estimate.computeMib,
        total: estimate.totalMib,
      },
      runtime_config: {
        ...rc,
        ngl: estimate.recommendedNgl,
        ctx_size: ctxSize,
        cache_type_k: cacheK,
        cache_type_v: cacheV,
        fit: fitVal,
        max_tokens: maxTokens,
      },
    },
    null,
    2
  );

  const ollamaModelfile = [
    `FROM ./${quant.gguf_file}`,
    `PARAMETER num_ctx ${ctxSize}`,
    `PARAMETER num_gpu ${estimate.recommendedNgl}`,
    `PARAMETER temperature ${rc.temperature}`,
    `PARAMETER top_p ${rc.top_p}`,
    `PARAMETER top_k ${rc.top_k}`,
  ].join('\n');

  const cleanOrigin = siteOrigin.replace(/\/+$/, '');
  const confName = `${quant.file_stem}.conf`;
  const presetUrl = `${cleanOrigin}${quant.aicli_conf_path}`;

  const aicliBash = `curl -fsSL "${presetUrl}" -o "\${AI_CLI_ROOT:-$HOME/Documents/ai-cli}/presets/${confName}" && ai install-model "${quant.hf_resolve_url}"`;
  const aicliPowerShell = `$p = Join-Path ($(if($env:AI_CLI_ROOT){$env:AI_CLI_ROOT}else{"$HOME\\Documents\\ai-cli"})) "presets\\${confName}"; Invoke-WebRequest -Uri "${presetUrl}" -OutFile $p; ai install-model "${quant.hf_resolve_url}"`;

  return {
    estimate,
    confText,
    confFilename: confName,
    llamaArgs,
    jsonConfig,
    ollamaModelfile,
    aicliBash,
    aicliPowerShell,
  };
}
