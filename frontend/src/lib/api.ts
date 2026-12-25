import type {
  AnswerBlock,
  ArxivCategory,
  Citation,
  CompareCell,
  CompareRow,
  DemoAnswer,
  Paper,
  SearchFilters,
} from "../types";
import { ALL_CATEGORIES } from "../types";

interface ApiPaper {
  arxiv_id: string;
  title?: string;
  abstract?: string;
  authors?: string[];
  published?: string | null;
  categories?: string[];
  citations?: number;
  venue?: string;
  tldr?: string;
  license?: string;
  html_url?: string;
  pdf_url?: string;
  url?: string;
}

interface ApiCitation {
  index: number;
  arxiv_id: string;
  section?: string;
  url?: string;
  text?: string;
  verified?: boolean;
}

interface ApiClaim {
  claim_text: string;
  citation_indices?: number[];
  verified?: boolean;
}

interface ApiTableRow {
  arxiv_id: string;
  title?: string;
  task?: string;
  method?: string;
  datasets?: string[];
  metrics?: string[];
  result?: string;
  citation_indices?: number[];
  field_verification?: Record<string, boolean>;
  field_citation_indices?: Record<string, number[]>;
  display?: Record<string, string | string[]>;
}

interface ApiResponse {
  answer: string;
  review?: string;
  papers?: ApiPaper[];
  claims?: ApiClaim[];
  citations?: ApiCitation[];
  table?: ApiTableRow[];
  unverified_flags?: string[];
  degraded?: boolean;
  error_code?: string | null;
  error?: {
    code: string;
    message: string;
    details?: unknown;
    retryable: boolean;
  };
}

interface ApiStreamState {
  progress?: string | null;
  progress_detail?: Record<string, number> | null;
  result: ApiResponse;
}

export interface WorkspaceResult {
  answer: DemoAnswer;
  papers: Paper[];
  citations: Citation[];
  compareRows: CompareRow[];
  unverifiedFlags: string[];
  degraded: boolean;
  errorCode?: string;
  progress?: string;
  progressDetail?: Record<string, number>;
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

function toPaper(paper: ApiPaper): Paper {
  const categories = (paper.categories ?? []).filter(
    (category): category is ArxivCategory =>
      ALL_CATEGORIES.includes(category as ArxivCategory),
  );
  const abstract = paper.abstract ?? "";
  const url = paper.url ?? paper.html_url ?? "";

  return {
    id: paper.arxiv_id,
    arxivId: paper.arxiv_id,
    title: paper.title ?? paper.arxiv_id,
    authors: paper.authors ?? [],
    published: paper.published ?? "",
    categories,
    citations: paper.citations ?? 0,
    venue: paper.venue ?? "Не указано",
    tldr: paper.tldr ?? abstract,
    abstract,
    relevance: 0,
    license: paper.license === "cc" ? "cc" : "other",
    pdfUrl: paper.pdf_url ?? "",
    htmlUrl: paper.html_url ?? url,
  };
}

function toCitation(citation: ApiCitation): Citation {
  return {
    id: `c${citation.index}`,
    paperId: citation.arxiv_id,
    section: citation.section ?? "",
    url: citation.url ?? "",
    quote: citation.text ?? "",
    verified: citation.verified,
  };
}

function cellText(value: string | string[] | undefined): string {
  if (value === undefined || value === null) return "";
  if (Array.isArray(value)) return value.filter(Boolean).join(", ");
  return value.trim();
}

function toCompareCell(
  original: string | string[] | undefined,
  field: string,
  row: ApiTableRow,
): CompareCell {
  const originalText = cellText(original);
  const displayValue = cellText(row.display?.[field]);
  const citationIndex =
    row.field_citation_indices?.[field]?.[0] ?? row.citation_indices?.[0];
  return {
    value: displayValue || originalText || "Не извлечено",
    citationId: citationIndex ? `c${citationIndex}` : undefined,
    unverified: !row.field_verification?.[field],
  };
}

function toCompareRow(row: ApiTableRow): CompareRow {
  return {
    paperId: row.arxiv_id,
    cells: {
      task: toCompareCell(row.task, "task", row),
      method: toCompareCell(row.method, "method", row),
      datasets: toCompareCell(row.datasets, "datasets", row),
      metrics: toCompareCell(row.metrics, "metrics", row),
      result: toCompareCell(row.result, "result", row),
    },
  };
}

function toAnswerBlocks(
  answer: string,
  review: string,
  claims: ApiClaim[],
): AnswerBlock[] {
  const blocks = claims.map((claim) => ({
    text: claim.claim_text,
    citationIds: (claim.citation_indices ?? []).map((index) => `c${index}`),
    unverified: !claim.verified,
  }));

  if (blocks.length === 0 && answer) {
    blocks.push({ text: answer, citationIds: [], unverified: false });
  }
  if (review) {
    blocks.push({ text: `Краткий обзор: ${review}`, citationIds: [], unverified: false });
  }
  return blocks;
}

function toWorkspaceResult(filters: SearchFilters, payload: ApiResponse): WorkspaceResult {
  const citations = (payload.citations ?? []).map(toCitation);
  return {
    answer: {
      question: filters.query,
      summary: toAnswerBlocks(payload.answer, payload.review ?? "", payload.claims ?? []),
    },
    papers: (payload.papers ?? []).map(toPaper),
    citations,
    compareRows: (payload.table ?? []).map(toCompareRow),
    unverifiedFlags: payload.unverified_flags ?? [],
    degraded: payload.degraded ?? false,
    errorCode: payload.error_code ?? undefined,
  };
}

export async function queryBackend(
  filters: SearchFilters,
  signal: AbortSignal,
  onUpdate?: (result: WorkspaceResult) => void,
  onProgress?: (progress: string) => void,
): Promise<WorkspaceResult> {
  const response = await fetch(`${API_BASE_URL}/query/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({
      question: filters.query,
      mode: "test",
      period: { from: filters.from, to: filters.to },
      categories: filters.categories,
    }),
    signal,
  });

  if (!response.ok) {
    const payload = (await response.json().catch(() => ({}))) as ApiResponse & { detail?: string };
    throw new Error(
      payload.error?.message ?? payload.detail ?? `Backend вернул HTTP ${response.status}`,
    );
  }
  if (!response.body) throw new Error("Backend не открыл поток ответа.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult: WorkspaceResult | undefined;

  function handleFrame(frame: string) {
    let event = "message";
    const data: string[] = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
    }
    if (!data.length) return;
    const message = JSON.parse(data.join("\n")) as ApiResponse | ApiStreamState;
    if (event === "error") {
      const error = message as ApiResponse;
      throw new Error(error.error?.message ?? "Ошибка потока ответа от backend.");
    }
    if (event === "state") {
      const state = message as ApiStreamState;
      onProgress?.(state.progress ?? "");
      const update = toWorkspaceResult(filters, state.result);
      update.progress = state.progress ?? undefined;
      update.progressDetail = state.progress_detail ?? undefined;
      onUpdate?.(update);
    }
    if (event === "done") {
      finalResult = toWorkspaceResult(filters, message as ApiResponse);
      onUpdate?.(finalResult);
    }
  }

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    let separator = buffer.match(/\r?\n\r?\n/);
    while (separator?.index !== undefined) {
      handleFrame(buffer.slice(0, separator.index));
      buffer = buffer.slice(separator.index + separator[0].length);
      separator = buffer.match(/\r?\n\r?\n/);
    }
    if (done) break;
  }

  if (buffer.trim()) handleFrame(buffer);
  if (!finalResult) throw new Error("Поток ответа завершился без итогового события.");
  return finalResult;
}