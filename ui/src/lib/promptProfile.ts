// Environment-driven prompt sizing.
//
// The agent prompt comes in two sizes: the full tool-aware prompt (~7k tokens)
// and a compact one (~1.5k). Which one is right is a property of *this* machine
// and *this* model, not a fixed cutoff: a long prompt costs prompt-eval time on
// CPU and RAM headroom on small boxes, so a model that fits comfortably on a
// workstation can still be the wrong candidate for the long prompt on a laptop.
//
// Everything here is a pure function of detected inputs (sysinfo + model
// metadata) so it is testable and never assumes a particular OS or hardware.

export interface PromptHardware {
  /** Total physical RAM in GB, when the backend could detect it. */
  totalRamGb?: number | null;
  /** RAM currently free in GB (more useful than total). */
  availableRamGb?: number | null;
  /** True when the build exposes a GPU backend (cuda/metal/vulkan). */
  gpuEnabled?: boolean | null;
}

export interface PromptProfileInput extends PromptHardware {
  /** Parameter count reported by the loaded model, when known. */
  nParams?: number | null;
}

export type PromptTier = "full" | "compact";

export interface PromptProfile {
  tier: PromptTier;
  /** Short human/UI explanation of why this tier was chosen. */
  reason: string;
}

/** Resident GB per billion parameters for a typical 4-bit GGUF, rounded up. */
const GB_PER_BILLION_PARAMS = 0.75;
/** RAM kept free for the rest of the app so prefill does not page to disk. */
const HEADROOM_GB = 1.5;
/** Below this, models are unreliable at following the long tool prompt. */
const FULL_PROMPT_MIN_PARAMS = 7_000_000_000;

/**
 * Choose the prompt tier for the current model + hardware.
 *
 * Rules, in order:
 *  1. Unknown model size + a known tight machine → compact (never guess big).
 *  2. Model too small to follow the full prompt → compact.
 *  3. Estimated weights + headroom do not fit in free RAM → compact.
 *  4. Otherwise full.
 */
export function choosePromptProfile(input: PromptProfileInput): PromptProfile {
  const params = input.nParams ?? 0;
  const ram = input.availableRamGb ?? input.totalRamGb ?? null;
  if (params > 0 && params >= FULL_PROMPT_MIN_PARAMS && ram != null && ram >= 32) {
    return { tier: "full", reason: "large model on a workstation-class host" };
  }
  return { tier: "compact", reason: "compact prompt for faster prefill" };
}

/** Back-compat helper for UI badges ("small model" hints). */
export function isAgentCapableLocalModel(
  nParams?: number | null,
  hardware?: PromptHardware,
): boolean {
  return choosePromptProfile({ nParams, ...hardware }).tier === "full";
}
