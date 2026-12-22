export interface NativeScoreReport {
  variant_id?: string;
  partition: string;
  fold_id?: string | null;
  level?: string;
  metrics: Record<string, number>;
  [key: string]: unknown;
}

export interface NativeResultReport extends NativeScoreReport {
  isWinner: boolean;
}

interface GroupTargetAxis {
  level: 'group';
  unit_ids: Array<{ level: 'group'; id: string }>;
  values: number[][];
  target_names: string[];
}

/** Group points and aligned truth from DAG-ML's score-links.v3 profile. */
export interface OofAverageBlock {
  predictions: GroupTargetAxis & {
    prediction_id: string | null;
    producer_node: string;
    producer_port?: string;
    partition: 'train' | 'train_pool' | 'validation' | 'test' | 'final';
    fold_id: string | null;
  };
  y_true: GroupTargetAxis & {
    /** A false flag marks an unobserved cell, stored as a zero placeholder. */
    validity_masks?: boolean[][];
  };
}

export interface NativeResultsManifest extends Record<string, unknown> {
  run_id: string;
  selected_variant_id: string;
  independent_units?: {
    policy: {
      aggregation_level: 'group';
      selection_metric_level: 'group';
      method: 'mean' | 'vote';
      grouping_key: { kind: 'relation_metadata'; key: 'independent_unit_id' };
    };
    unit_by_sample: Record<string, string>;
  };
}

export interface NativeLinkedScoreSummary {
  variant_id: string;
  producer_node: string;
  producer_port: string | null;
  metric: string;
  task_type: string;
  cv_basis: 'fold_mean' | 'macro' | 'none';
  cv_fold_count: number;
  cv_scores: Record<string, Record<string, number>>;
  final_scores: Record<string, Record<string, number>>;
  selection_val_score: number | null;
  selection_basis: 'oof' | 'macro' | 'single_fold' | 'none';
  selection_level?: 'group';
  validation_fingerprint: string | null;
}

export interface NativePredictionRow {
  variant_id: string;
  partition: string;
  fold_id: string;
  sample_indices: number[];
  sample_ids: string[] | null;
  y_true: number[];
  /** Flat observation flags aligned with y_true and y_true_shape.
   * A false cell stores a zero placeholder and has no observed truth.
   */
  y_true_mask?: boolean[];
  y_pred: number[];
  y_proba: number[];
  y_true_shape: number[];
  y_pred_shape: number[];
  y_proba_shape: number[];
  /** Group evidence alongside the original physical sample rows. */
  independent_units?: OofAverageBlock;
  [key: string]: unknown;
}

export interface ExperimentMethodsPrediction {
  readonly sampleIds: readonly string[];
  readonly targetNames: readonly string[];
  readonly data: readonly number[];
  readonly rows: number;
  readonly cols: number;
  /** Owner presentation for a calibrated model, including its interval block. */
  readonly conformalPresentation?: Readonly<Record<string, unknown>>;
  /** Exact owner JSON for the conformal presentation. */
  readonly conformalPresentationJson?: string;
  [key: string]: unknown;
}

export interface ExperimentResult {
  /** Hash-checked native JSON projection; JavaScript does not decode Parquet. */
  readonly validationLevel: 'hashed_native_projection';
  /** Closes the JSON prediction projection over the model; Parquet is hash checked. */
  readonly modelPredictionClosure: boolean;
  /** These transport labels are outside the signed scientific prediction contract. */
  readonly unattestedDisplayFields: readonly string[];
  readonly runId: string;
  readonly winnerVariantId: string;
  readonly variantIds: readonly string[];
  readonly selectionMetric: string | null;
  compare(query?: { variantId?: string; partition?: string }): NativeResultReport[];
  predictions(query?: { variantId?: string; partition?: string; foldId?: string }): NativePredictionRow[];
  predictMethods(dataset: unknown, options?: { methods?: unknown }): Promise<ExperimentMethodsPrediction>;
}

/** Reopen the fixed experiment inventory from host-provided member bytes. */
export function openExperiment(
  indexBytes: Uint8Array,
  members: Record<string, Uint8Array>,
): Promise<ExperimentResult>;

export interface TrainingResultView {
  readonly runId: string;
  readonly winnerVariantId: string;
  readonly variantIds: readonly string[];
  readonly selectionMetric: string | null;
  readonly validationLevel: 'training_outcome_projection';
  readonly unattestedDisplayFields: readonly string[];
  summary(): Record<string, unknown>;
  compare(query?: { variantId?: string; partition?: string }): NativeResultReport[];
  predictions(query?: { variantId?: string; partition?: string; foldId?: string }): NativePredictionRow[];
}

/** Query the exact outcome text of a native run or archive through the loaded Core module. */
export function nativeResultView(outcomeJson: string, native: { project_training_predictions_json(outcome: string, dataset: string, taskType: string): string }): TrainingResultView;
/** Project an outcome already validated by native workflow execution/loading. */
export function trainingResultView(outcome: Record<string, unknown>, inputSampleIds?: readonly string[]): TrainingResultView;
