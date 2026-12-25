export interface EvaluativeModifierItem {
  target: string;
  target_type: string;
  modifiers: string[];
}

export interface OutletFramingComparison {
  article_id: string;
  source: string;
  title: string;
  lead: string;
  url: string;
  published_at: string;
  passive_ratio: number;
  passive_count: number;
  svo_count: number;
  voice_markers: string[];
  framing_cluster_id: number | null;
  framing_cluster_label: string | null;
  key_verbs: string[];
  evaluative_modifiers: EvaluativeModifierItem[];
  unique_claims: string[];
}

export interface WordingDifference {
  target: string;
  target_type: string;
  by_outlet: Record<string, string[]>;
}

export interface ActorOutletStats {
  article_id: string;
  source: string;
  total_mentions: number;
  subject_count: number;
  object_count: number;
  passive_count: number;
  agent_ratio: number;
  patient_ratio: number;
  passive_ratio: number;
  modifiers: string[];
  associated_verbs: string[];
}

export interface ActorFramingComparison {
  entity_name: string;
  agency_gap: number;
  outlets: ActorOutletStats[];
}

export interface ClaimSourceSentence {
  article_id: string;
  source: string;
  text: string;
  similarity: number;
}

export interface ClaimComparisonItem {
  cluster_id: string;
  representative: string;
  coverage_count: number;
  total_articles: number;
  coverage_ratio: number;
  coverage_category: string;
  outlets_present: string[];
  outlets_absent: string[];
  source_sentences: ClaimSourceSentence[];
}

export interface FramingClusterItem {
  cluster_id: number;
  label: string;
  article_ids: string[];
  sources: string[];
  centroid_description: Record<string, number>;
  focus_claim?: string | null;
  top_verbs?: string[];
}

export interface EventMetrics {
  avg_passive_ratio: number;
  max_passive_ratio: number;
  min_passive_ratio: number;
  shared_claim_count: number;
  single_outlet_claim_count: number;
  entity_count: number;
  framing_cluster_count: number;
}

export interface StructuredEventResult {
  event_id: string;
  slug: string;
  date: string;
  updated_at: string;
  headline: string;
  neutral_summary: string;
  key_entities: string[];
  source_count: number;
  article_count: number;
  sources: string[];
  highlights: string[];
  articles: OutletFramingComparison[];
  wording_differences: WordingDifference[];
  actor_framing: ActorFramingComparison[];
  claims: ClaimComparisonItem[];
  framing_clusters: FramingClusterItem[];
  metrics: EventMetrics;
}

export interface FeedStats {
  feeds_total: number;
  feeds_succeeded: number;
  feeds_failed: number;
  failed_feeds: string[];
  raw_items_count: number;
  deduped_items_count: number;
}

export interface EventsSnapshot {
  date: string;
  generated_at: string;
  event_count: number;
  available_dates: string[];
  events: StructuredEventResult[];
  feed_stats?: FeedStats;
}
