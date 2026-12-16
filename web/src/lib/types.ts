export type MeasurementSource = 'colab_cuda_verified' | 'local_verified' | 'seed_demo_calibrated';

export interface ModelArchitecture {
  params_b: number;
  active_params_b: number;
  is_moe: boolean;
  num_layers: number;
  num_kv_heads: number;
  head_dim: number;
  context_limit: number;
  license: string;
  family: string;
  architecture_type: string;
  supports_thinking: boolean;
  supports_mtp: boolean;
  mmproj_file?: string;
  release_date?: string;
}

export interface HardwareProfile {
  environment: string;
  gpu_name: string;
  gpu_vram_gb: number;
  system_ram_gb: number;
  memory_bandwidth_gbps: number;
  backend: string;
  cpu_model: string;
  colab_cu_per_hour: number;
  run_duration_s: number;
}

export interface EvalTaskDetailItem {
  id: string;
  category: string;
  check_type: string;
  passed: boolean;
  score?: number;
  input_tokens?: number;
  output_tokens?: number;
  reasoning_tokens?: number;
  cost_usd_1_5?: number;
  latency_s?: number;
  ttft_ms?: number;
  gen_tps?: number;
  final_net_worth_usd?: number;
  roi_pct?: number;
  passed_checks?: string[];
  failed_checks?: string[];
  error?: string;
  artifact_html?: string;
  artifact_html_url?: string;
  artifact_code?: string;
}

export interface GpuCatalogEntry {
  id: string;
  label: string;
  vram_gb: number;
  bandwidth_gbps: number;
  colab_cu_per_hour: number;
  backend: string;
}

export interface RuntimeConfig {
  model_slug: string;
  quant_name: string;
  hf_repo: string;
  hf_file: string;
  hf_resolve_url: string;
  ngl: number;
  offload_mode: string;
  ctx_size: number;
  batch_size: number;
  ubatch_size: number;
  cache_type_k: string;
  cache_type_v: string;
  flash_attn: string;
  fit: string;
  reasoning: string;
  thinking_level: string;
  max_tokens: number;
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  presence_penalty: number;
  spec_type: string;
  mtp: string;
  override_tensor: string;
}

export interface QuantEntry {
  quant_name: string;
  quantizer?: string;
  variant_id?: string;
  quant_slug: string;
  file_stem: string;
  gguf_file: string;
  shard_files: string[];
  hf_repo: string;
  hf_resolve_url: string;
  bpw: number;
  file_size_gb: number;
  is_reference: boolean;
  is_pareto: boolean;
  fits_32gb_envelope?: boolean;
  offload_strategy?: string;
  quality_score: number;
  pp512_tps: number;
  tg128_tps: number;
  ttft_ms: number;
  vram_weights_mib: number;
  vram_kv_8k_mib: number;
  vram_kv_32k_mib: number;
  vram_total_8k_mib: number;
  vram_total_32k_mib: number;
  fits_tiers_8k_gb: number[];
  fits_tiers_32k_gb: number[];
  min_tier_8k_gb: number | null;
  ppl_wikitext2: number | null;
  ppl_delta_vs_ref: number | null;
  kl_divergence: number | null;
  eval_pass_rate: number | null;
  eval_json_valid_rate: number | null;
  eval_code_pass_rate: number | null;
  domain_scores?: Record<string, number>;
  intelligence_index?: number;
  overall_score?: number;
  total_input_tokens?: number;
  total_output_tokens?: number;
  total_reasoning_tokens?: number;
  simulated_cost_usd_1_5?: number;
  total_eval_duration_s?: number;
  vending_net_worth_usd?: number | null;
  vending_roi_pct?: number | null;
  avg_eval_tps?: number | null;
  eval_speculative_mode?: string;
  hardware_profile?: HardwareProfile;
  eval_tasks_detail?: EvalTaskDetailItem[];
  eval_tasks_completed?: number;
  eval_tasks_total?: number;
  is_partial?: boolean;
  gpu_measured: string;
  llama_cpp_build: string;
  measured_at: string;
  runtime_config: RuntimeConfig;
  aicli_conf_path: string;
  json_bundle_path: string;
  aicli_conf_text: string;
  aicli_commands: {
    preset_url: string;
    conf_filename: string;
    bash: string;
    powershell: string;
  };
  llama_server_command: string;
  notes: string;
}

export interface ModelRecord {
  slug: string;
  name: string;
  creator: string;
  hf_base_repo: string;
  hf_gguf_repo: string;
  measurement_source: MeasurementSource;
  description: string;
  tags: string[];
  updated_at: string;
  architecture: ModelArchitecture;
  sweet_spot_quant: string;
  sweet_spot_quality: number;
  sweet_spot_tg128: number;
  sweet_spot_vram_8k_gb: number;
  sweet_spot_intelligence?: number;
  sweet_spot_overall?: number;
  sweet_spot_domain_scores?: Record<string, number>;
  best_intelligence_index?: number;
  best_intelligence_quant?: string;
  best_overall_score?: number;
  best_overall_quant?: string;
  min_tier_8k_gb: number | null;
  quants: QuantEntry[];
}

export interface GpuTierEntry {
  model_slug: string;
  model_name: string;
  creator: string;
  params_b: number;
  active_params_b: number;
  is_moe: boolean;
  measurement_source: MeasurementSource;
  best_quant: string;
  quality_score: number;
  tg128_tps: number;
  pp512_tps: number;
  vram_8k_gb: number;
  kl_divergence: number | null;
  intelligence_index?: number;
  overall_score?: number;
  aicli_conf_path: string;
}

export interface GeneratedDataset {
  generated_at: string;
  site_base_url: string;
  summary: {
    total_models: number;
    total_quants: number;
    verified_models: number;
    vram_tiers_gb: number[];
    expected_tasks_total?: number;
  };
  models: ModelRecord[];
  gpu_tiers: Record<string, GpuTierEntry[]>;
  gpu_catalog?: GpuCatalogEntry[];
  domain_weights?: Record<string, number>;
}
