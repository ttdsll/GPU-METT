"""METT 설계 탐색의 Streamlit 화면."""
from __future__ import annotations

from html import escape
from pathlib import Path
import sys
import time

import pandas as pd
import streamlit as st
import torch

from mett2_v2 import search_mett_design


st.set_page_config(page_title="METT: Two-Stage Phase II Design", layout="wide")
STYLE_PATH = Path(__file__).resolve().parents[1] / ".streamlit" / "style.css"
APP_NSIM = 10_000
APP_SEED = 840130
APP_DTYPE = torch.float64
APP_MAX_LIST_ROWS = 30
APP_DEFAULT_LIST_ROWS = 10
APP_EPS_ALPHA = 0.020
APP_EPS_BETA = 0.025
APP_WEIBULL_SHAPE = 2.0
APP_GAMMA_SHAPE = 2.0
APP_LOGNORMAL_SIGMA = 0.5
DEFAULT_INPUTS = {"median_null": 3.0, "median_alt": 5.0, "M": 54, "n1_start": 3}
# 선택 이름은 짧게 표시하고, 서로 다른 두 허용오차의 수식은 도움말에 둔다.
SELECTION_METHODS = {
    "Targets (± ε)": "r_style",
    "Upper limits (≤)": "upper_bound_en",
}
DISTRIBUTIONS = {"Exponential": "exponential", "Uniform": "uniform",
                 "Weibull": "weibull", "Gamma": "gamma", "Lognormal": "lognormal"}


def _inject_styles():
    # 화면 스타일은 계산 및 입력 코드와 분리해 유지한다.
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _render_header():
    st.markdown("""
    <div class="app-header"><h1>METT: Two-Stage Phase II Design</h1>
    <p>Median Event Time Test</p></div>
    """, unsafe_allow_html=True)

def _sidebar_device():
    st.sidebar.markdown("### METT")
    available = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    device = st.sidebar.selectbox("Compute device", available,
        format_func=lambda x: "CPU" if x == "cpu" else "GPU · CUDA", key="mett_device")
    if device == "cuda":
        st.sidebar.caption(torch.cuda.get_device_name(0))
    elif sys.platform == "darwin":
        st.sidebar.caption("This Mac runs METT on the CPU using float64 precision.")
    elif "cuda" not in available:
        st.sidebar.caption("METT uses this computer’s CPU because PyTorch did not detect a CUDA GPU.")
    else:
        st.sidebar.caption("CPU selected. Select GPU · CUDA for faster searches.")
    st.sidebar.divider()
    with st.sidebar.expander("Trial terms", expanded=False):
        null_median = st.session_state.get("mett_null_median", DEFAULT_INPUTS["median_null"])
        alt_median = st.session_state.get("mett_alt_median", DEFAULT_INPUTS["median_alt"])
        # 긴 용어 설명은 필요할 때만 열어 결과와 입력 공간을 간결하게 둔다.
        for term, explanation in (
            ("n₁ · Stage 1 sample size", "Number of patients whose outcomes are used at the interim analysis."),
            ("n · Maximum total sample size", "Planned total if the trial continues to the final stage."),
            ("M · Sample size limit", "Largest total sample size allowed in the design search (n ≤ M)."),
            ("λ₁ · Interim threshold", "Stop early for insufficient activity if the interim median survival in months is at or below this value."),
            ("λ₂ · Final threshold", "Reject the null hypothesis if the final median survival in months exceeds this value."),
            ("H₀ · Null hypothesis", f"The assumed population median event time under H₀ is {null_median:g} months."),
            ("H₁ · Alternative hypothesis", f"The assumed population median event time under H₁ is {alt_median:g} months."),
            ("Accrual rate", "Average number of patients enrolled per month."),
            ("Follow-up time", "Time in months from the last patient’s enrollment to the final analysis."),
            ("α̂, β̂ · Estimated error rates", "Estimated type I and type II error rates. Estimated power under H₁ is 1−β̂."),
            ("PET · Probability of early termination", "Probability of stopping at interim for futility. PET0 is estimated under H₀ and PET1 under H₁."),
            ("EN · Expected sample size", "Mean number of patients enrolled under H₀ (EN0) or H₁ (EN1)."),
            ("ED · Expected duration", "Mean trial duration in months under H₀ (ED0) or H₁ (ED1)."),
        ):
            st.markdown(f"**{term}**")
            st.caption(explanation)
    return device

def _design_inputs(device):
    with st.container(key="mett_inputs"):
        st.markdown('<div class="input-title">Trial parameters</div>', unsafe_allow_html=True)
        # 분포 선택칸의 오른쪽 끝을 아래 H₁ 중앙값 입력 열과 맞춘다.
        distribution_column, shape_column = st.columns(2, gap="large", vertical_alignment="bottom")
        distribution_label = distribution_column.selectbox("Survival distribution", list(DISTRIBUTIONS),
            key="mett_distribution", help="Assumed parametric distribution of patient survival times.")
        weibull_shape = APP_WEIBULL_SHAPE
        gamma_shape = APP_GAMMA_SHAPE
        lognormal_sigma = APP_LOGNORMAL_SIGMA
        if distribution_label == "Weibull":
            weibull_shape = shape_column.number_input("Weibull shape", min_value=.01,
                value=APP_WEIBULL_SHAPE, step=.1, format="%.2f", key="mett_weibull_shape",
                help="Weibull shape is shared by H₀ and H₁. When shape = 1, survival times follow an exponential distribution. The scale is set separately for each hypothesis to match its median.")
        elif distribution_label == "Gamma":
            gamma_shape = shape_column.number_input("Gamma shape", min_value=.01,
                value=APP_GAMMA_SHAPE, step=.1, format="%.2f", key="mett_gamma_shape",
                help="Gamma shape is shared by H₀ and H₁. When shape = 1, survival times follow an exponential distribution. The scale is set separately for each hypothesis to match its median.")
        elif distribution_label == "Lognormal":
            lognormal_sigma = shape_column.number_input("Lognormal log SD", min_value=.01,
                value=APP_LOGNORMAL_SIGMA, step=.1, format="%.2f", key="mett_lognormal_sigma",
                help="Standard deviation of log survival time, shared by H₀ and H₁. The entered median survival is preserved.")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown('<div class="section-title">Survival</div>', unsafe_allow_html=True)
            a, b = st.columns(2, vertical_alignment="bottom")
            median_null = a.number_input("H₀ median (months)", min_value=.1,
                value=DEFAULT_INPUTS["median_null"], step=.1, key="mett_null_median",
                help="Reference median survival under the null hypothesis (H₀), in months. This is the survival level against which improvement is assessed.")
            median_alt = b.number_input("H₁ median (months)", min_value=.1,
                value=DEFAULT_INPUTS["median_alt"], step=.1, key="mett_alt_median",
                help="Median survival expected under the alternative hypothesis: the improvement the trial aims to detect. Must exceed the null median.")
        with right:
            st.markdown('<div class="section-title">Trial conduct</div>', unsafe_allow_html=True)
            M = int(st.number_input("M (max patients)", min_value=2, value=DEFAULT_INPUTS["M"], step=1,
                key="mett_sample_limit", help="Upper limit for the total sample size n in the search."))
            a, b = st.columns(2, vertical_alignment="bottom")
            accrual_rate = a.number_input("Accrual rate (patients/month)", min_value=.01, value=1.04, step=.01, format="%.2f",
                key="mett_accrual", help="Average number of patients expected to enroll each month.")
            followup = b.number_input("Follow-up time (months)", min_value=0., value=24., step=1.,
                key="mett_followup", help="Time from the last patient enrollment to the final analysis.")
        # 한 입력 영역에 모으되 선택 방식을 바꾸면 오류율 입력칸이 즉시 바뀌게 한다.
        with st.expander("Advanced settings", expanded=False):
            method_label = st.selectbox("Use α and β as", list(SELECTION_METHODS),
                key="mett_selection_method",
                help="Targets (± ε): |α̂ − α| < ε₁ and |β̂ − β| < ε₂, using separate tolerances. For each n₁, keep the closest design, then check both tolerances. Upper limits (≤): α̂ ≤ α and β̂ ≤ β; consider all passing designs. Both methods select the lowest expected sample size under H₀.")
            selection_rule = SELECTION_METHODS[method_label]
            st.caption("Defaults: n₁ from 3 to M−1; λ₁ and λ₂ from the H₀ to H₁ median (months).")
            a, b, c = st.columns(3)
            n1_start_override = a.number_input("n₁ min", min_value=1, value=None, placeholder="Auto", step=1,
                help="Defaults to 3, or 1 when M is 2.")
            n1_end = b.number_input("n₁ max", min_value=1, value=None, placeholder="Auto", step=1,
                help="Defaults to M−1.")
            n_step = int(c.number_input("n step", min_value=1, value=1, step=1))
            a, b, c, d, e, f = st.columns(6)
            lambda1_min = a.number_input("λ₁ min", min_value=0., value=None, placeholder="Auto", step=.1,
                help="Defaults to the null median survival.")
            lambda1_max = b.number_input("λ₁ max", min_value=0., value=None, placeholder="Auto", step=.1,
                help="Defaults to the alternative median survival.")
            lambda1_step = c.number_input("λ₁ step", min_value=.01, value=.1, step=.05, format="%.2f")
            lambda2_min = d.number_input("λ₂ min", min_value=0., value=None, placeholder="Auto", step=.1,
                help="Defaults to the null median survival.")
            lambda2_max = e.number_input("λ₂ max", min_value=0., value=None, placeholder="Auto", step=.1,
                help="Defaults to the alternative median survival.")
            lambda2_step = f.number_input("λ₂ step", min_value=.01, value=.1, step=.05, format="%.2f")
        st.markdown(f'<div class="section-title">{"Error targets" if selection_rule == "r_style" else "Error targets and limits"}</div>',
            unsafe_allow_html=True)
        if selection_rule == "r_style":
            a, b, c, d = st.columns(4)
            alpha = a.number_input("Target α", .001, .999, .05, .01, format="%.3f",
                key="mett_target_alpha",
                help="Target type I error rate. The entered tolerance permits estimates on either side of this target.")
            beta = b.number_input("Target β", .001, .999, .20, .01, format="%.3f",
                key="mett_target_beta",
                help="Target type II error rate; target power is 1 − β. The tolerance permits estimates on either side.")
            eps_alpha = c.number_input("α tolerance (ε₁)", .001, .500, APP_EPS_ALPHA, .005, format="%.3f",
                help="Allowed absolute difference from target α. For 0.05 ± 0.02, 0.03 < estimated α < 0.07; boundaries are excluded.")
            eps_beta = d.number_input("β tolerance (ε₂)", .001, .500, APP_EPS_BETA, .005, format="%.3f",
                help="Allowed absolute difference from target β. For 0.20 ± 0.025, 0.175 < estimated β < 0.225; boundaries are excluded.")
        else:
            a, b = st.columns(2)
            alpha = a.number_input("Target α (upper limit)", .001, .999, .05, .01, format="%.3f",
                key="mett_limit_alpha", help="Design target used as the upper limit for estimated type I error α.")
            beta = b.number_input("Target β (upper limit)", .001, .999, .20, .01, format="%.3f",
                key="mett_limit_beta", help="Design target used as the upper limit for estimated type II error β; power is 1 − β.")
            eps_alpha, eps_beta = None, None
        submitted = st.button("Find designs", type="primary", key="mett_search_button")
    return submitted, dict(alpha=alpha, beta=beta, M=M, median_null=median_null, median_alt=median_alt,
        accrual_rate=accrual_rate, followup=followup, nsim=APP_NSIM, eps_alpha=eps_alpha, eps_beta=eps_beta,
        n1_start=int(n1_start_override) if n1_start_override is not None else min(DEFAULT_INPUTS["n1_start"], M-1),
        n1_end=int(n1_end) if n1_end is not None else M-1, n_step=n_step,
        lambda1_min=median_null if lambda1_min is None else lambda1_min,
        lambda1_max=median_alt if lambda1_max is None else lambda1_max, lambda1_step=lambda1_step,
        lambda2_min=median_null if lambda2_min is None else lambda2_min,
        lambda2_max=median_alt if lambda2_max is None else lambda2_max, lambda2_step=lambda2_step,
        distribution=DISTRIBUTIONS[distribution_label], weibull_shape=weibull_shape,
        gamma_shape=gamma_shape, lognormal_sigma=lognormal_sigma,
        top_k=APP_MAX_LIST_ROWS, seed=APP_SEED, device=device, dtype=APP_DTYPE,
        selection_rule=selection_rule)

def _format_candidate(candidate):
    # 설계값 네 개를 같은 크기의 칸에 배치하고, 아래 시험 진행 설명과 제목을 연결한다.
    values = (("Stage 1 (n₁)", str(candidate["n1"])),
        ("Maximum total (n)", str(candidate["n"])),
        ("Interim threshold (λ₁)", f"{candidate['lambda1']:.2f} months"),
        ("Final threshold (λ₂)", f"{candidate['lambda2']:.2f} months"))
    cells = ''.join(f'<div class="summary-item"><span>{escape(label)}</span>'
        f'<strong>{escape(value)}</strong></div>' for label, value in values)
    return f'''<div class="result-card"><h3>Trial plan</h3>
        <div class="summary-grid">{cells}</div></div>'''


def _format_outcome_summary(candidate):
    # 오류율과 검정력도 표에 모아 H₀/H₁ 결과를 중복 문장 없이 비교하게 한다.
    rows = (("Type I error (α̂)", f"{candidate['alphahat']:.4f}", "—"),
        ("Type II error (β̂)", "—", f"{candidate['betahat']:.4f}"),
        ("Power (1−β̂)", "—", f"{candidate['powerhat']:.4f}"),
        ("PET", f"{candidate['PET0']:.1%}", f"{candidate['PET1']:.1%}"),
        ("EN", f"{candidate['EN']:.2f}", f"{candidate['EN1']:.2f}"),
        ("ED (months)", f"{candidate['mean_trial_time']:.2f}",
            f"{candidate['mean_trial_time1']:.2f}"))
    cells = ''.join(f'<tr><th scope="row">{label}</th><td>{h0}</td><td>{h1}</td></tr>'
        for label, h0, h1 in rows)
    return f'''<div class="outcome-card"><h3>Estimated outcomes</h3>
        <table class="outcome-table"><thead><tr><th scope="col">Measure</th>
        <th scope="col">H₀</th><th scope="col">H₁</th></tr></thead>
        <tbody>{cells}</tbody></table></div>'''


def _render_design_explanation(candidate):
    n1, total = candidate["n1"], candidate["n"]
    additional = candidate["stage2_additional"]
    subject_unit = "subject" if n1 == 1 else "subjects"
    patient_unit = "patient" if additional == 1 else "patients"
    # Protocol wording follows Park and Chen (2023), Figure 2.
    st.subheader("Decision rule")
    st.write(
        f"At an interim, based on {n1} {subject_unit}, if the observed median event time "
        f"is smaller than or equal to {candidate['lambda1']:.3f} months, we stop the study "
        f"for futility. Otherwise, we additionally accrue {additional} {patient_unit} for the second stage."
    )
    st.write(
        f"At the end of trial, based on all {total} subjects, if the observed median event time "
        f"is larger than {candidate['lambda2']:.3f} months, we reject a null hypothesis."
    )


def _candidate_frame(rows):
    # 표와 CSV는 같은 간결한 기호를 쓰고, 뜻과 단위는 Trial terms에서 설명한다.
    columns = {"n1": "n1", "n": "n", "lambda1": "λ1", "lambda2": "λ2",
        "alphahat": "α̂", "betahat": "β̂", "powerhat": "1−β̂",
        "PET0": "PET0", "EN": "EN0", "mean_trial_time": "ED0",
        "PET1": "PET1", "EN1": "EN1", "mean_trial_time1": "ED1"}
    # 선택 계산에 쓰인 오류거리는 유지하되 결과 표와 CSV에는 표시하지 않는다.
    return pd.DataFrame(rows)[list(columns)].rename(columns=columns)


def _render_results(run):
    result, elapsed, params = run["result"], run["elapsed"], run["params"]
    selection_rule = params["selection_rule"]
    st.divider()
    st.subheader("Search results")
    if result["status"] != "ok":
        st.info("No design met the selected criteria in this search range.")
        return
    candidate = result["recommendation"]
    with st.container(key="mett_results_body"):
        st.markdown(f'<div class="result-summary-row">{_format_candidate(candidate)}'
            f'{_format_outcome_summary(candidate)}</div>', unsafe_allow_html=True)
        with st.container(key="mett_trial_explanation"):
            _render_design_explanation(candidate)
    st.caption(f"{result['counts']['evaluated']:,} designs evaluated · {elapsed:.2f} s · "
        f"{'GPU (CUDA)' if params['device'] == 'cuda' else 'CPU'}")
    # 충분한 상위 설계를 저장하고 표 행 수만 바꿔도 탐색을 다시 실행하지 않는다.
    with st.expander("Design list and CSV", expanded=False):
        rows_to_show = int(st.number_input("Rows to show", min_value=1, max_value=APP_MAX_LIST_ROWS,
            value=APP_DEFAULT_LIST_ROWS, step=1, key="mett_display_rows",
            help="Changes only the displayed table and CSV; the search is not repeated."))
        candidates = _candidate_frame(result["candidates"][:rows_to_show])
        st.caption(f"Showing {len(candidates)} of {result['counts']['selection_eligible']} matching designs. "
            "The first row is the selected design.")
        # 화면에서만 자리수를 맞추고 CSV에는 계산된 원시 수치를 그대로 담는다.
        formats = {"n1": "%d", "n": "%d", "λ1": "%.2f", "λ2": "%.2f",
            "α̂": "%.4f", "β̂": "%.4f", "1−β̂": "%.4f",
            "PET0": "%.4f", "PET1": "%.4f", "EN0": "%.2f", "EN1": "%.2f",
            "ED0": "%.2f", "ED1": "%.2f"}
        display_columns = {name: st.column_config.NumberColumn(name, format=fmt,
            alignment="right", width="small") for name, fmt in formats.items()}
        st.dataframe(candidates, hide_index=True, width="stretch",
            column_config=display_columns, row_height=38)
        st.download_button("Download listed designs (CSV)", candidates.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"mett_{params['distribution']}_{selection_rule}.csv", mime="text/csv")



def _friendly_error(error):
    message = str(error)
    translations = {
        "median_alt는 median_null보다 큰 양수여야 합니다.": "Alternative median survival must exceed null median survival.",
        "목표 중앙생존기간은 기준값보다 커야 합니다.": "Alternative median survival must exceed null median survival.",
        "1 <= n1_start <= n1_end < M이어야 합니다.": "Stage 1 bounds must satisfy 1 ≤ n₁ min ≤ n₁ max < M.",
        "0 <= 시작값 <= 끝값이고 간격은 양수여야 합니다.": "Threshold bounds must be nonnegative and ordered from minimum to maximum, with a positive step.",
        "격자 시작값, 끝값, 간격은 유한해야 합니다.": "Search bounds and steps must be finite numbers.",
        "CUDA를 요청했지만 현재 환경에서 사용할 수 없습니다.": "GPU is no longer available. Select CPU and try again.",
        "두 중앙생존기간은 유한해야 합니다.": "Both median survival values must be finite numbers.",
        "accrual_rate는 유한한 양수여야 합니다.": "Accrual rate must be a finite positive number.",
        "followup은 유한한 0 이상 수여야 합니다.": "Follow-up must be a finite nonnegative number.",
        "목표 근접 방식의 eps_alpha와 eps_beta는 유한한 양수여야 합니다.":
            "Target-error matching requires positive, finite α and β tolerances.",
    }
    if message in translations:
        return translations[message]
    if "out of memory" in message.lower():
        return "Not enough memory for this search. Reduce the search range or use a larger grid step."
    import logging
    logging.getLogger(__name__).error("METT search failed: %s", message)
    return "The search could not be completed. Check the trial parameters and search bounds, then try again. If it persists, contact the app maintainer."


def main():
    _inject_styles()
    device = _sidebar_device()
    _render_header()
    submitted, params = _design_inputs(device)
    if submitted:
        # 새 검색이 실패해도 이전 설계를 현재 입력의 결과처럼 보여주지 않는다.
        st.session_state.pop("last_mett_run", None)
        with st.status("Finding designs…", expanded=True) as status:
            with st.container(key="mett_search_progress"):
                progress = st.progress(0.)
                detail = st.empty()
            detail.caption("Preparing simulations…")
            started = time.perf_counter()
            def update_progress(current, total):
                progress.progress(current/total)
                detail.caption(f"{current/total:.0%} complete · {time.perf_counter()-started:.1f} s elapsed")
            try:
                result = search_mett_design(**params, progress_callback=update_progress)
                elapsed = time.perf_counter()-started
                progress.progress(1.)
                detail.caption(f"Search completed in {elapsed:.2f} s")
                status.update(label="Search complete" if result["status"] == "ok" else "Search complete · no matching design",
                    state="complete", expanded=False)
                st.session_state["last_mett_run"] = dict(result=result, elapsed=elapsed, params=params)
            except (ValueError, TypeError, RuntimeError) as error:
                progress.empty()
                status.update(label="Search could not be completed", state="error", expanded=True)
                st.error(_friendly_error(error))
    run = st.session_state.get("last_mett_run")
    if run is not None and run["params"] == params:
        _render_results(run)
    elif run is not None:
        st.caption("Inputs changed. Select Find designs to update the results.")
    elif not submitted:
        st.markdown('''<div class="empty-state">Results will appear here after you select Find designs.</div>''',
            unsafe_allow_html=True)


if __name__ == "__main__":
    main()
