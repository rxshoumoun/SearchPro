# SearchPro Future Scope

Audience: M.Tech and PhD students, academic scholars, and independent
researchers.

SearchPro gives cited reports and guidance-only research plans. The items
below extend that support without doing the research for the user. Guidance
features explain methods and steps; they do not run experiments, collect
data, or present results as findings.

## 1. Hypothesis Formulation

Goal: help the user turn a problem statement into clear, testable
hypotheses.

Planned features:

- **Guided hypothesis builder.** From the chat topic and research plan,
  generate candidate hypotheses with clear independent, dependent, and
  control variables.
- **Problem-to-hypothesis mapping.** Show how each hypothesis relates to the
  problem statement, research questions, and objectives.
- **Operational definitions.** Prompt the user to define each variable in
  measurable terms, including units, scales, and data sources.
- **Null and alternative forms.** Show paired null and alternative
  hypotheses (H0 and H1) and explain the direction of expected effects, if
  any.
- **Falsifiability check.** Flag vague or untestable claims and ask for a
  condition that would prove the hypothesis wrong.
- **Hypothesis register.** Keep a table of hypotheses per chat with version
  history, rationale, and linked sources.
- **Citation support.** Any factual claim about the topic uses the same
  valid-citation rules as reports and plans.

Guardrail: the tool only helps state and refine hypotheses. It does not
claim that a hypothesis is proven or tested.

## 2. Significance Testing

Goal: guide the user on choosing and understanding statistical tests. The
app explains the method; it does not replace a statistician or run the
user's study.

Planned features:

- **Test chooser.** A short decision guide based on research question, data
  type (continuous, ordinal, categorical), number of groups, paired or
  independent samples, and distribution assumptions. Examples: t-test, ANOVA,
  chi-square, Mann-Whitney U, Wilcoxon, correlation, regression.
- **Assumption checklist.** Normality, independence, variance equality,
  sample size, outliers, and what to do when an assumption fails.
- **Power and sample size planner.** Explain effect size, significance
  level (alpha), power, and sample size trade-offs, with worked formulas and
  links to tools such as G*Power, Python, R, and JASP.
- **Interpretation guide.** Explain p-values, confidence intervals, effect
  sizes, practical significance, Type I and Type II errors, and multiple
  comparison corrections.
- **Reporting template.** Provide a fill-in template for methods and
  results (test used, assumptions checked, statistic, degrees of freedom,
  p-value, effect size, confidence interval).
- **Optional data workspace (later).** Let the user load their own CSV to
  run descriptive checks and suggested tests, with clear disclaimers and no
  automatic submission of data.
- **Plan integration.** Add a "Analysis plan" section to the research plan
  that lists candidate tests and checks, citing the sources that support
  each method.

Guardrail: the app gives guidance and calculation support. It does not
decide ethics approval, data collection, or final conclusions.

## 3. IPR Techniques

Goal: help students and researchers understand intellectual property rights
(IPR) and protect their work early.

Planned features:

- **IPR basics guide.** Plain-language comparison of patents, copyright,
  trademarks, designs, trade secrets, and research data rights, with typical
  use cases for academic work.
- **Novelty and prior art search plan.** Guide the user to define the
  inventive concept, list keywords and CPC/IPC classes, search patent
  databases, and record search dates and findings. This is a search plan,
  not a freedom-to-operate opinion.
- **Disclosure checklist.** Explain what counts as public disclosure
  (paper, conference talk, thesis, poster, code, demo) and why timing before
  filing matters.
- **Invention disclosure form helper.** Provide a structured template for
  title, problem, existing solutions, novelty, inventors, funding, and
  evidence.
- **Lab notebook and evidence trail.** Suggest ways to keep dated notes,
  version control, and contributor records.
- **Publication and licensing guidance.** Explain options for journal
  articles, theses, open-source licences, data sharing agreements, and
  technology transfer office processes.
- **Milestone timeline.** Suggest steps such as prior art search, invention
  disclosure, provisional filing, and IPR cell review.
- **Plan integration.** Add an "IPR and dissemination" section to the
  research plan when the user enables it.

Guardrail: all IPR content is educational guidance, not legal advice. The
user should confirm decisions with an institutional IPR cell or a patent
attorney.

## 4. Other Planned Improvements

- **Real SearXNG deployment check.** Add a startup check and clear message
  when SearXNG is not reachable.
- **Embedding model setup.** Add `nomic-embed-text` setup help or a fallback
  embedding model so local RAG ranking works out of the box.
- **Full-chat export.** Export all turns and the research plan together in
  Markdown, plain text, and reference formats (BibTeX, RIS).
- **Local time display.** Convert stored UTC timestamps to the user's local
  time zone in the UI.
- **Reference manager.** Save sources to a chat library, tag them, and note
  why each source matters.
- **PDF and document context.** Let the user attach extracted PDF text as
  extra evidence for a specific question, with citations that mark the
  document source.
- **Multi-model support and cost view.** Show provider, model, and run time
  per report and plan.
- **Researcher profiles.** Save the user's field, methods preference, and
  target venue so plans and problem statements suit M.Tech, PhD, or
  independent research goals.
- **Evaluation harness.** Add automated citation-validity and plan-section
  checks against a fixed test set to guard output quality.
