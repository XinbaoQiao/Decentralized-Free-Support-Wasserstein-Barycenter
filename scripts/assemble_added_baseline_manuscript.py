from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import sys
from typing import TypeGuard
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.added_baseline_provenance import (  # noqa: E402
    artifact_record,
    validate_bound_artifact,
    validate_provenance_root,
)


FIGURE_MEMBER = "Figures/decentralized_baseline_wb_objective_curves.pdf"
ICLR_FIGURE_MEMBER = "iclr2026/decentralized_baseline_wb_objective_curves.pdf"
MAIN_MEMBER = "Sections/5_experiments.tex"
APPENDIX_MEMBER = "Sections/Appendices/Experiments.tex"
BIB_MEMBER = "mybib.bib"
EXPECTED_SOURCE_ZIP_SHA256 = (
    "9355521a66b18b505fc9d7614348ef75f18b9e4a02055b9acc6e9400ceef2567"
)
EXPECTED_CURVE_METHOD_IDS = (
    "ours_decentralized_free_support_itg",
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
    "zhang_2023_a2dwb",
)
EXPECTED_TIMING_METHOD_IDS = EXPECTED_CURVE_METHOD_IDS
EXPECTED_METHOD_COLORS = {
    "ours_decentralized_free_support_itg": "#b23a48",
    "uribe_2018_distributed_agd": "#0072b2",
    "dvurechenskii_2018_apdsgd": "#d55e00",
    "kroshnin_2019_accelerated_dual": "#56b4e9",
    "zhang_2023_a2dwb": "#7a5195",
}
EXPECTED_CURVE_MARKERS = {
    "ours_decentralized_free_support_itg": "^",
    "uribe_2018_distributed_agd": "s",
    "dvurechenskii_2018_apdsgd": "D",
    "kroshnin_2019_accelerated_dual": "o",
    "zhang_2023_a2dwb": "X",
}
EXPECTED_RUNTIME_BAR_HATCHES = {
    "ours_decentralized_free_support_itg": "///",
    "uribe_2018_distributed_agd": r"\\\\",
    "dvurechenskii_2018_apdsgd": "xx",
    "kroshnin_2019_accelerated_dual": "..",
    "zhang_2023_a2dwb": "---",
}
EXPECTED_OBJECTIVE_AXIS_LIMITS = (
    0.07309520803814361,
    0.2394245074974851,
)
EXPECTED_RUNTIME_AXIS_LIMITS = (
    -93.84792971003795,
    922.8379754787574,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, *, label: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid {label} JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} JSON root must be an object")
    return payload


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _is_finite_nonnegative_number(value: object) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _validate_checkpoint_observation(
    sample: object,
    *,
    method_id: str,
    seed: str,
) -> None:
    if not isinstance(sample, dict):
        raise ValueError(f"appendix sidecar seed {seed} {method_id} must be an object")
    stable_observed = sample.get("stable_observed")
    right_censored = sample.get("right_censored")
    if not isinstance(stable_observed, bool) or not isinstance(right_censored, bool):
        raise ValueError(
            f"appendix sidecar seed {seed} {method_id} must record boolean "
            "stable_observed and right_censored fields"
        )
    if stable_observed == right_censored:
        raise ValueError(
            f"appendix sidecar seed {seed} {method_id} must make stable_observed "
            "and right_censored complementary"
        )

    checkpoint_time = sample.get("checkpoint_observation_time_seconds")
    wall_clock = sample.get("wall_clock")
    if not _is_finite_nonnegative_number(checkpoint_time) or not _is_finite_nonnegative_number(
        wall_clock
    ):
        raise ValueError(
            f"appendix sidecar seed {seed} {method_id} must contain finite checkpoint-aligned "
            "observation time and wall_clock"
        )
    if not math.isclose(
        float(checkpoint_time), float(wall_clock), rel_tol=0.0, abs_tol=1.0e-12
    ):
        raise ValueError(
            f"appendix sidecar seed {seed} {method_id} wall_clock must equal its "
            "checkpoint-aligned observation time"
        )

    checkpoint_round = sample.get("checkpoint_round")
    horizon_round = sample.get("observation_horizon_round")
    if (
        not isinstance(checkpoint_round, int)
        or isinstance(checkpoint_round, bool)
        or checkpoint_round <= 0
        or not isinstance(horizon_round, int)
        or isinstance(horizon_round, bool)
        or horizon_round < checkpoint_round
    ):
        raise ValueError(
            f"appendix sidecar seed {seed} {method_id} has invalid checkpoint/horizon rounds"
        )
    stable_round = sample.get("stable_round")
    if stable_observed:
        if stable_round != checkpoint_round:
            raise ValueError(
                f"appendix sidecar seed {seed} {method_id} must bind an observed stable round "
                "to the checkpoint"
            )
    elif stable_round is not None or checkpoint_round != horizon_round:
        raise ValueError(
            f"appendix sidecar seed {seed} {method_id} must record an unobserved stable "
            "threshold as a horizon lower-bound/right-censor, not a stable round"
        )


def _resolve_recorded_path(value: object, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty path")
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _validated_protocol_amendment(
    value: object,
    *,
    provenance_root: dict[str, object],
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("render sidecar is missing protocol_amendment")
    expected_strings = {
        "schema": "a2dwb_post_formal_protocol_amendment_provenance_v1",
        "id": "a2dwb_cancellation_ratio_category_error_amendment_v1",
        "status": "post_formal_protocol_amendment",
        "legacy_gate": "cancellation_ratio_bounded",
        "replacement_gate": "softmax_reconstruction_error_bounded",
        "numerical_audit_protocol": "a2dwb_softmax_centered_extended_precision_v2",
    }
    for field, expected in expected_strings.items():
        if value.get(field) != expected:
            raise ValueError(f"protocol amendment has invalid {field}")
    reason = value.get("reason")
    if not isinstance(reason, str) or "condition proxy" not in reason:
        raise ValueError("protocol amendment reason must identify the condition-proxy category error")
    for field in (
        "gamma_reopened",
        "screening_or_ranking_reopened",
        "legacy_formal_metrics_reused_as_pass_evidence",
    ):
        if value.get(field) is not False:
            raise ValueError(f"protocol amendment requires {field}=false")

    qualification = value.get("qualification")
    root_qualification = provenance_root.get("qualification")
    if not isinstance(qualification, dict) or not isinstance(root_qualification, dict):
        raise ValueError("protocol amendment is missing qualification evidence")
    qualification_path = _resolve_recorded_path(
        qualification.get("artifact"),
        label="protocol amendment qualification artifact",
    )
    root_qualification_path = _resolve_recorded_path(
        root_qualification.get("path"),
        label="render provenance qualification path",
    )
    qualification_sha256 = qualification.get("sha256")
    if (
        qualification_path != root_qualification_path
        or not qualification_path.is_file()
        or not _is_sha256(qualification_sha256)
        or qualification_sha256 != root_qualification.get("sha256")
        or _sha256(qualification_path) != qualification_sha256
    ):
        raise ValueError("protocol amendment qualification evidence is unbound")

    thresholds = value.get("numerical_audit_thresholds")
    if (
        not isinstance(thresholds, dict)
        or thresholds.get("max_expression_relative_error") != 1.0658141036401506e-14
        or thresholds.get("max_softmax_input_reconstruction_error") != 1.0e-12
        or thresholds.get("max_primal_weight_l1_reconstruction_error") != 1.0e-10
    ):
        raise ValueError("protocol amendment numerical audit thresholds are invalid")
    reference_precision = value.get("reference_precision")
    if (
        not isinstance(reference_precision, dict)
        or reference_precision.get("dtype") != "longdouble"
        or int(reference_precision.get("bits", -1))
        <= int(reference_precision.get("float64_bits", -1))
    ):
        raise ValueError("protocol amendment reference precision is invalid")

    legacy = value.get("failed_formal_manifest")
    if not isinstance(legacy, dict):
        raise ValueError("protocol amendment is missing failed-formal evidence")
    legacy_path = _resolve_recorded_path(
        legacy.get("artifact"),
        label="protocol amendment failed formal manifest",
    )
    legacy_sha256 = legacy.get("sha256")
    if (
        not legacy_path.is_file()
        or not _is_sha256(legacy_sha256)
        or _sha256(legacy_path) != legacy_sha256
        or legacy.get("failed_seeds") != [3431, 3457]
        or legacy.get("legacy_failure_gate") != "cancellation_ratio_bounded"
        or legacy.get("legacy_metrics_reused_as_pass_evidence") is not False
        or not _is_sha256(legacy.get("source_contract_sha256"))
        or not _is_sha256(legacy.get("legacy_qualification_sha256"))
    ):
        raise ValueError("protocol amendment failed-formal evidence is invalid")
    return json.loads(json.dumps(value, allow_nan=False))


def _validate_render_contracts(
    figure_summary: dict[str, object],
    table_sidecar: dict[str, object],
    *,
    provenance_root: dict[str, object],
) -> dict[str, object]:
    rendering = figure_summary.get("rendering_contract")
    if not isinstance(rendering, dict):
        raise ValueError("figure summary is missing rendering_contract")
    if tuple(rendering.get("curve_method_ids", ())) != EXPECTED_CURVE_METHOD_IDS:
        raise ValueError("figure summary must contain the exact five-method objective contract")
    if tuple(rendering.get("timing_method_ids", ())) != EXPECTED_TIMING_METHOD_IDS:
        raise ValueError("figure summary must contain the exact five-method timing contract")
    if (
        rendering.get("x_axis_label") != "Round"
        or tuple(rendering.get("objective_axis_limits", ()))
        != EXPECTED_OBJECTIVE_AXIS_LIMITS
        or tuple(rendering.get("runtime_axis_limits", ()))
        != EXPECTED_RUNTIME_AXIS_LIMITS
    ):
        raise ValueError("figure summary changed the frozen Figure 3 axis contract")
    if (
        rendering.get("method_colors") != EXPECTED_METHOD_COLORS
        or rendering.get("curve_markers") != EXPECTED_CURVE_MARKERS
        or rendering.get("runtime_bar_hatches")
        != EXPECTED_RUNTIME_BAR_HATCHES
    ):
        raise ValueError("figure summary differs from the controlled five-method visual contract")
    figure_methods = figure_summary.get("methods")
    if not isinstance(figure_methods, dict) or set(figure_methods) != set(
        EXPECTED_CURVE_METHOD_IDS
    ):
        raise ValueError("figure summary methods differ from the five-method contract")
    raw_provenance_seeds = provenance_root.get("seeds")
    if not isinstance(raw_provenance_seeds, list):
        raise ValueError("render provenance root is missing its seed set")

    table_methods = table_sidecar.get("methods")
    if not isinstance(table_methods, dict) or set(table_methods) != set(
        EXPECTED_CURVE_METHOD_IDS
    ):
        raise ValueError("appendix sidecar must contain exactly five methods")
    for method_id in EXPECTED_TIMING_METHOD_IDS:
        method = table_methods.get(method_id)
        wall_clock = method.get("wall_clock") if isinstance(method, dict) else None
        if (
            not isinstance(wall_clock, dict)
            or not _is_finite_nonnegative_number(wall_clock.get("mean"))
            or not _is_finite_nonnegative_number(wall_clock.get("std"))
        ):
            raise ValueError(
                f"appendix sidecar must contain finite checkpoint-aligned wall-clock "
                f"summary for {method_id}"
            )
    per_seed = table_sidecar.get("per_seed")
    if not isinstance(per_seed, dict) or len(per_seed) != 5:
        raise ValueError("appendix sidecar must contain five per-seed audits")
    for index, (seed, methods) in enumerate(sorted(per_seed.items())):
        if not isinstance(methods, dict) or set(methods) != set(EXPECTED_CURVE_METHOD_IDS):
            raise ValueError(f"appendix sidecar seed {seed} has an invalid method set")
        for method_id in EXPECTED_TIMING_METHOD_IDS:
            _validate_checkpoint_observation(
                methods.get(method_id), method_id=method_id, seed=str(seed)
            )
    constraints = table_sidecar.get("controlled_comparator_constraints")
    if (
        not isinstance(constraints, dict)
        or constraints.get("right_censor_visual_semantics")
        != "upward_arrow_no_bar_top_text"
        or constraints.get("fully_observed_uncertainty")
        != "five_seed_sample_standard_deviation"
    ):
        raise ValueError("appendix sidecar is missing the controlled-comparator constraints")

    figure_amendment = figure_summary.get("protocol_amendment")
    table_amendment = table_sidecar.get("protocol_amendment")
    if figure_amendment != table_amendment:
        raise ValueError("figure summary and table sidecar protocol amendments differ")
    return _validated_protocol_amendment(
        figure_amendment,
        provenance_root=provenance_root,
    )


def _validate_pdf(path: Path) -> None:
    data = path.read_bytes()
    if not data.startswith(b"%PDF-"):
        raise ValueError("Figure 3 input is not a PDF")
    eof_index = data.rstrip().rfind(b"%%EOF")
    startxref_index = data.rfind(b"startxref", 0, eof_index)
    trailer_index = data.rfind(b"trailer", 0, startxref_index)
    xref_index = data.rfind(b"xref", 0, trailer_index)
    if min(eof_index, startxref_index, trailer_index, xref_index) < 0:
        raise ValueError("Figure 3 PDF is structurally incomplete")
    offset_text = data[startxref_index + len(b"startxref") : eof_index].strip().splitlines()
    try:
        declared_xref = int(offset_text[0])
    except (IndexError, ValueError) as exc:
        raise ValueError("Figure 3 PDF has an invalid startxref") from exc
    if declared_xref != xref_index:
        raise ValueError("Figure 3 PDF startxref does not identify its xref table")


def _replace_once(text: str, old: str, new: str, *, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"{label} replacement expected exactly once, found {count}")
    return text.replace(old, new, 1)


def _replace_figure_block(main_text: str, figure_snippet: str) -> str:
    start_token = r"\usetikzlibrary{calc,patterns}"
    end_token = r"\newcommand{\costbar}"
    label_token = r"\label{fig:decentralized_baseline_wb_objective_curves}"
    if main_text.count(start_token) != 1:
        raise ValueError("source Figure 3 start token must occur exactly once")
    if main_text.count(end_token) != 1:
        raise ValueError("source Figure 3 end token must occur exactly once")
    if main_text.count(label_token) != 1:
        raise ValueError("source manuscript must contain exactly one Figure 3 label")
    start = main_text.find(start_token)
    end = main_text.find(end_token)
    label_index = main_text.find(label_token)
    if not (0 <= start < label_index < end):
        raise ValueError("source Figure 3 tokens and label are not in the expected order")
    if figure_snippet.count(label_token) != 1:
        raise ValueError("generated Figure 3 snippet must contain exactly one expected label")
    patched = main_text[:start] + figure_snippet.strip() + "\n\n" + main_text[end:]
    if patched.count(label_token) != 1:
        raise ValueError("patched manuscript must contain exactly one Figure 3 label")
    return patched


def _validated_source_members(archive: zipfile.ZipFile) -> list[str]:
    infos = archive.infolist()
    names = [item.filename for item in infos]
    if len(names) != len(set(names)):
        raise ValueError("source ZIP contains duplicate member names")
    for name in names:
        pure = PurePosixPath(name)
        if (
            not name
            or "\\" in name
            or pure.is_absolute()
            or any(part in {"", ".", ".."} for part in pure.parts)
            or str(pure) != name.rstrip("/")
        ):
            raise ValueError(f"source ZIP contains an unsafe or noncanonical member: {name!r}")
    return [item.filename for item in infos if not item.is_dir()]


def _replace_enclosing_table(appendix_text: str, table_text: str) -> str:
    label_token = r"\label{tab:decentralized-baseline-comparison}"
    label_index = appendix_text.find(label_token)
    if label_index < 0 or appendix_text.find(label_token, label_index + 1) >= 0:
        raise ValueError("appendix must contain exactly one decentralized comparison table label")
    start = appendix_text.rfind(r"\begin{table*}[t]", 0, label_index)
    end_start = appendix_text.find(r"\end{table*}", label_index)
    if start < 0 or end_start < 0:
        raise ValueError("cannot locate the enclosing decentralized comparison table")
    end = end_start + len(r"\end{table*}")
    if table_text.count(label_token) != 1:
        raise ValueError("generated appendix table must contain exactly one expected label")
    return appendix_text[:start] + table_text.strip() + appendix_text[end:]


def _patch_main(main_text: str, figure_snippet: str) -> str:
    old_setup = (
        r"We compare the decentralized free-support solver in "
        r"\cref{alg:interpolation_then_gossip} with three representative fixed-support "
        r"decentralized WB methods~\citep{8619160,NEURIPS2018_161882dd,pmlr-v97-kroshnin19a} "
        r"and a centralized free-support reference~\citep{pmlr-v32-cuturi14}."
    )
    new_setup = (
        r"We compare the decentralized free-support solver in "
        r"\cref{alg:interpolation_then_gossip} with three established fixed-support "
        r"decentralized WB baselines~\citep{8619160,NEURIPS2018_161882dd,pmlr-v97-kroshnin19a}, "
        r"a controlled fixed-support comparator based on "
        r"A$^2$DWB~\citep{zhang2023asynchronous}, and a centralized free-support "
        r"reference~\citep{pmlr-v32-cuturi14}."
    )
    main_text = _replace_once(main_text, old_setup, new_setup, label="main setup")
    main_text = _replace_figure_block(main_text, figure_snippet)
    old_result = (
        r"\textbf{\Cref{fig:decentralized_baseline_wb_objective_curves} shows that learning "
        r"the support improves both solution quality and efficiency under the same 64-point budget.}"
        "\n"
        r"For solver comparisons under equal suppot budgets, "
        r"\cref{alg:interpolation_then_gossip} achieves a $34.5\%$ lower WB objective than "
        r"fixed-support baselines. Relative to the best fixed-support value for each resource "
        r"metric, it reduces the rounds to stability, computation, communication, and wall-clock "
        r"time by $98.7\%$, $98.7\%$, $94.8\%$, and $96.5\%$, respectively; numerical results "
        r"are reported in \cref{tab:decentralized-baseline-comparison}."
    )
    new_result = (
        r"\textbf{\Cref{fig:decentralized_baseline_wb_objective_curves} compares five external "
        r"exact-EMD trajectories under the common 64-location budget.} "
        r"A$^2$DWB is a fixed-support controlled comparator rather than a paper-exact "
        r"reproduction; one A$^2$DWB Round is a normalized full-network sweep of 1,024 "
        r"activations. The right panel reports checkpoint-aligned observed wall-clock time "
        r"for all five implementations; the controlled simulator observation is not a "
        r"paper-exact or equal-protocol speed claim. All methods retain the declared "
        r"external-objective stable-suffix rule, with missing hits reported as horizon "
        r"lower bounds/right-censors using upward arrows without bar-top text labels. "
        r"Fully observed bars use the five-seed sample standard deviation. Objectives "
        r"and resource accounting for all five methods are reported in "
        r"\cref{tab:decentralized-baseline-comparison}."
    )
    return _replace_once(main_text, old_result, new_result, label="main Figure 3 result")


def _patch_appendix(appendix_text: str, table_text: str) -> str:
    old_protocol = r"""All methods use the same barycenter budget, $m=64$, and the same unjittered
$8\times8$ grid initialization. The fixed-support baselines retain this grid
and optimize only its weights, whereas \cref{alg:interpolation_then_gossip}
uses it only as an initial ordered support and subsequently moves the atoms.
Agents communicate over an exponential graph with $9{,}728$ undirected edges
and Metropolis mixing. We compare against the decentralized fixed-support
methods of \citet{8619160}, \citet{NEURIPS2018_161882dd}, and
\citet{pmlr-v97-kroshnin19a}. Every method runs for $R=500$ outer rounds; the
trajectory figure shows only rounds 0--160 for readability. Round-500
objectives are recomputed by exact EMD on the independent evaluation measures.

Resource use is summarized at a post-hoc, method-specific \emph{stable round}:
the first round whose objective is within $0.1\%$ of that run's minimum and
whose entire remaining suffix stays within the same band. Compute,
communication, and wall-clock totals are accumulated only through this round.
Thus, these quantities measure stabilization relative to each method's own
attained objective, not time to a common objective threshold. See
\cref{tab:app_baseline_hyperparams,tab:decentralized-baseline-comparison}."""
    new_protocol = r"""All methods use the same barycenter budget, $m=64$, and the same unjittered
$8\times8$ support grid. The fixed-support methods retain this grid and optimize
only its weights, whereas \cref{alg:interpolation_then_gossip} subsequently moves
the atoms. Agents communicate over the same exponential graph with $9{,}728$
undirected edges and Metropolis mixing. In addition to the three established
fixed-support baselines~\citep{8619160,NEURIPS2018_161882dd,pmlr-v97-kroshnin19a},
we report a controlled fixed-support comparator based on
A$^2$DWB~\citep{zhang2023asynchronous}. It is not a paper-exact reproduction:
it uses the project data, support, and graph, and is evaluated by exact EMD on
the independent evaluation measures.

After the first formal validator run, we identified a category error in treating
the legacy cancellation-ratio state-decomposition condition proxy as a measured
floating-point error. In a versioned post-formal protocol amendment, that hard
gate was replaced by direct extended-precision expression, softmax-input, and
primal-weight reconstruction audits. The training-only screening and ranking
were not reopened, $\gamma=0.01$ was unchanged, and the legacy formal metrics
were not reused as passing evidence; all five seeds were rerun under the amended
audit.

For A$^2$DWB, one Round is a normalized full-network sweep of all 1,024
activations. The stable checkpoint is the first observed round whose objective
is within $0.1\%$ of that run's minimum and whose remaining suffix stays in the
same band. A seed with no observed stable threshold is retained as a horizon
lower-bound/right-censored observation and is never treated as stable.
Checkpoint-aligned observation times, compute, communication, and activation
counters are reported for all five implementations. The controlled simulator
time is an observation, not a paper-exact or equal-protocol speed claim.
Right-censored figure entries use upward arrows without bar-top text labels;
fully observed entries report the five-seed sample standard deviation. See
\cref{tab:app_baseline_hyperparams,tab:decentralized-baseline-comparison}."""
    appendix_text = _replace_once(
        appendix_text,
        old_protocol,
        new_protocol,
        label="appendix Gaussian protocol",
    )
    appendix_text = _replace_enclosing_table(appendix_text, table_text)
    old_result = r"""\paragraph{Truncated-Gaussian benchmark.}
\Cref{tab:decentralized-baseline-comparison} quantifies the speed--quality
advantage visible in
\cref{fig:decentralized_baseline_wb_objective_curves}. Under the common
64-location budget, \cref{alg:interpolation_then_gossip} reaches the stability
criterion at round $4.2\pm0.4$ and attains a round-500 objective of
$0.0901\pm0.0009$. Using the lowest fixed-support value separately in each
resource column, this corresponds to reductions of $98.7\%$ in stable rounds,
$98.7\%$ in compute, $94.8\%$ in communication, and $96.5\%$ in estimated
wall-clock time. Its objective is $34.5\%$ lower than the best fixed-support
objective. Because all methods use 64 barycenter locations, the gain cannot be
attributed to a larger representation."""
    new_result = r"""\paragraph{Truncated-Gaussian benchmark.}
\Cref{tab:decentralized-baseline-comparison} reports each method's final external
exact-EMD objective and its method-specific stop/stable-checkpoint resource audit for all five
methods. The original four rows preserve the controlled comparison used by the
runtime panel. The A$^2$DWB row is marked as a controlled fixed-support
comparator and uses its actual cumulative counters; it should be read as
checkpoint evidence under the shared 64-location representation, not as an
equal-work or paper-exact speed ranking."""
    return _replace_once(
        appendix_text,
        old_result,
        new_result,
        label="appendix Gaussian result",
    )


def assemble(
    *,
    source_zip: Path,
    figure_pdf: Path,
    figure_tex: Path,
    appendix_table_tex: Path,
    figure_summary_json: Path,
    table_sidecar_json: Path,
    output_dir: Path,
    output_zip: Path,
) -> dict[str, object]:
    for path in (
        source_zip,
        figure_pdf,
        figure_tex,
        appendix_table_tex,
        figure_summary_json,
        table_sidecar_json,
    ):
        if not path.is_file():
            raise ValueError(f"required input is missing: {path}")
    if _sha256(source_zip) != EXPECTED_SOURCE_ZIP_SHA256:
        raise ValueError("source ZIP SHA256 differs from the frozen manuscript authority")
    _validate_pdf(figure_pdf)
    figure_summary = _load_json(figure_summary_json, label="figure summary")
    table_sidecar = _load_json(table_sidecar_json, label="table sidecar")
    figure_root = figure_summary.get("provenance_root")
    table_root = table_sidecar.get("provenance_root")
    if not isinstance(figure_root, dict) or not isinstance(table_root, dict):
        raise ValueError("figure summary and table sidecar must contain provenance_root")
    validate_provenance_root(figure_root, expected_num_seeds=5)
    validate_provenance_root(table_root, expected_num_seeds=5)
    if figure_root != table_root:
        raise ValueError("figure summary and table sidecar provenance roots differ")
    protocol_amendment = _validate_render_contracts(
        figure_summary,
        table_sidecar,
        provenance_root=figure_root,
    )
    figure_artifacts = figure_summary.get("rendered_artifacts")
    table_artifacts = table_sidecar.get("rendered_artifacts")
    if not isinstance(figure_artifacts, dict) or not isinstance(table_artifacts, dict):
        raise ValueError("render sidecars are missing rendered_artifacts")
    bindings = (
        (figure_artifacts.get("figure_pdf"), figure_pdf, "figure PDF"),
        (figure_artifacts.get("figure_tex"), figure_tex, "figure TeX"),
        (table_artifacts.get("table_tex"), appendix_table_tex, "appendix table TeX"),
    )
    for record, path, label in bindings:
        if not isinstance(record, dict):
            raise ValueError(f"render sidecar is missing {label} record")
        validate_bound_artifact(record, path, label=label)
    if output_dir.exists():
        raise ValueError(f"output manuscript directory must not already exist: {output_dir}")
    if output_zip.exists():
        raise ValueError(f"output manuscript ZIP must not already exist: {output_zip}")

    with zipfile.ZipFile(source_zip) as archive:
        source_members = _validated_source_members(archive)
        required_members = {FIGURE_MEMBER, ICLR_FIGURE_MEMBER, MAIN_MEMBER, APPENDIX_MEMBER, BIB_MEMBER}
        missing = sorted(required_members - set(source_members))
        if missing:
            raise ValueError(f"source ZIP is missing required members: {', '.join(missing)}")
        archive.extractall(output_dir)

    figure_snippet = figure_tex.read_text(encoding="utf-8")
    table_text = appendix_table_tex.read_text(encoding="utf-8")
    main_path = output_dir / MAIN_MEMBER
    appendix_path = output_dir / APPENDIX_MEMBER
    main_path.write_text(
        _patch_main(main_path.read_text(encoding="utf-8"), figure_snippet),
        encoding="utf-8",
    )
    appendix_path.write_text(
        _patch_appendix(appendix_path.read_text(encoding="utf-8"), table_text),
        encoding="utf-8",
    )
    shutil.copy2(figure_pdf, output_dir / FIGURE_MEMBER)
    shutil.copy2(figure_pdf, output_dir / ICLR_FIGURE_MEMBER)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in source_members:
            archive.write(output_dir / member, arcname=member)
    with zipfile.ZipFile(output_zip) as archive:
        output_members = [item.filename for item in archive.infolist() if not item.is_dir()]
        if output_members != source_members:
            raise ValueError("output ZIP member order/set differs from the frozen source ZIP")
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"output ZIP CRC validation failed at {bad_member}")

    provenance = {
        "claim_tier": "controlled-baseline",
        "source_zip": str(source_zip),
        "source_zip_sha256": _sha256(source_zip),
        "output_zip": str(output_zip),
        "output_zip_sha256": _sha256(output_zip),
        "figure_pdf": str(figure_pdf),
        "figure_pdf_sha256": _sha256(figure_pdf),
        "figure_tex": str(figure_tex),
        "figure_tex_sha256": _sha256(figure_tex),
        "appendix_table_tex": str(appendix_table_tex),
        "appendix_table_tex_sha256": _sha256(appendix_table_tex),
        "figure_summary": artifact_record(figure_summary_json),
        "table_sidecar": artifact_record(table_sidecar_json),
        "provenance_root": figure_root,
        "protocol_amendment": protocol_amendment,
        "member_count": len(source_members),
        "modified_members": [
            FIGURE_MEMBER,
            ICLR_FIGURE_MEMBER,
            MAIN_MEMBER,
            APPENDIX_MEMBER,
            BIB_MEMBER,
        ],
    }
    provenance_path = output_zip.with_suffix(".provenance.json")
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assemble a revised manuscript ZIP with the six-curve Figure 3 and appendix table."
    )
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument("--figure-pdf", type=Path, required=True)
    parser.add_argument("--figure-tex", type=Path, required=True)
    parser.add_argument("--appendix-table-tex", type=Path, required=True)
    parser.add_argument("--figure-summary-json", type=Path, required=True)
    parser.add_argument("--table-sidecar-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-zip", type=Path, required=True)
    args = parser.parse_args()
    provenance = assemble(
        source_zip=args.source_zip,
        figure_pdf=args.figure_pdf,
        figure_tex=args.figure_tex,
        appendix_table_tex=args.appendix_table_tex,
        figure_summary_json=args.figure_summary_json,
        table_sidecar_json=args.table_sidecar_json,
        output_dir=args.output_dir,
        output_zip=args.output_zip,
    )
    print(json.dumps(provenance, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
