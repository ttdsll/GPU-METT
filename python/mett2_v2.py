"""두 가지 선택 규칙으로 METT 설계를 탐색한다."""
from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np
import torch

from opres_v2 import SUPPORTED_DISTRIBUTIONS, batched_opres


def eps_count_bounds(target: float, eps: float, nsim: int) -> tuple[int, int]:
    """|횟수/nsim - target| < eps를 만족하는 최소·최대 정수 횟수.

    입력은 search_mett_design에서 검사한 양수 nsim과 유한한 target·eps다.
    입력 소수의 문자열을 정확한 십진수로 해석한다. 최소 > 최대면 통과 불가다.
    """
    # 십진수 경계를 정수 횟수로 변환해 반올림에 따른 통과 판정 변화를 막는다.
    target_exact, eps_exact = Fraction(str(target)), Fraction(str(eps))
    lower = math.floor((target_exact - eps_exact) * nsim) + 1
    upper = math.ceil((target_exact + eps_exact) * nsim) - 1
    return max(0, lower), min(nsim, upper)


def eps_feasible_mask(h0_rejections, h1_rejections, *, alpha, beta, eps_alpha, eps_beta, nsim):
    """원시 기각 횟수로 두 eps를 검사한다. 비율 반올림이나 여유 오차는 쓰지 않는다."""
    # α는 H0 기각 횟수, β는 H1 비기각 횟수로 판단한다.
    if not all(np.issubdtype(counts.dtype, np.integer) for counts in (h0_rejections, h1_rejections)):
        raise TypeError("eps 판정에는 비율이 아닌 정수 기각 횟수 배열이 필요합니다.")
    alpha_min, alpha_max = eps_count_bounds(alpha, eps_alpha, nsim)
    beta_min, beta_max = eps_count_bounds(beta, eps_beta, nsim)
    h1_nonrejections = nsim - h1_rejections
    return ((h0_rejections >= alpha_min) & (h0_rejections <= alpha_max) &
            (h1_nonrejections >= beta_min) & (h1_nonrejections <= beta_max))


def upper_bound_feasible_mask(h0_rejections, h1_rejections, *, alpha, beta, nsim):
    """원시 횟수로 alpha_hat<=alpha 및 beta_hat<=beta를 판정한다."""
    if not all(np.issubdtype(counts.dtype, np.integer) for counts in (h0_rejections, h1_rejections)):
        raise TypeError("상한 판정에는 정수 기각 횟수 배열이 필요합니다.")
    alpha_max = math.floor(Fraction(str(alpha)) * nsim)
    beta_max = math.floor(Fraction(str(beta)) * nsim)
    return ((h0_rejections <= alpha_max) &
            (nsim - h1_rejections <= beta_max))


def make_float_grid(start: float, stop: float, step: float) -> list[float]:
    """부동소수점 오차로 마지막 임계값이 빠지지 않도록 격자를 만든다."""
    if not all(math.isfinite(value) for value in (start, stop, step)):
        raise ValueError("격자 시작값, 끝값, 간격은 유한해야 합니다.")
    if start < 0 or stop < start or step <= 0:
        raise ValueError("0 <= 시작값 <= 끝값이고 간격은 양수여야 합니다.")
    count = int(math.floor((stop - start) / step + 1e-10)) + 1
    return [float(start + index * step) for index in range(count)]


def _validate_search_inputs(
    alpha, beta, M, median_null, median_alt, accrual_rate, followup, nsim,
    eps_alpha, eps_beta, n1_start, n1_end, n_step, top_k, distribution,
    weibull_shape, gamma_shape, lognormal_sigma, device, dtype, selection_rule,
):
    if not 0 < alpha < 1 or not 0 < beta < 1:
        raise ValueError("alpha와 beta는 0과 1 사이여야 합니다.")
    if not math.isfinite(median_null) or not math.isfinite(median_alt):
        raise ValueError("두 중앙생존기간은 유한해야 합니다.")
    if median_null <= 0 or median_alt <= median_null:
        raise ValueError("median_alt는 median_null보다 큰 양수여야 합니다.")
    if not isinstance(M, int) or isinstance(M, bool) or M < 2:
        raise ValueError("M은 2 이상의 정수여야 합니다.")
    if not isinstance(n1_start, int) or not isinstance(n1_end, int):
        raise ValueError("n1_start와 n1_end는 정수여야 합니다.")
    if not 1 <= n1_start <= n1_end < M:
        raise ValueError("1 <= n1_start <= n1_end < M이어야 합니다.")
    if not isinstance(n_step, int) or isinstance(n_step, bool) or n_step <= 0:
        raise ValueError("n_step은 양의 정수여야 합니다.")
    if not isinstance(nsim, int) or isinstance(nsim, bool) or nsim <= 0:
        raise ValueError("nsim은 양의 정수여야 합니다.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k는 양의 정수여야 합니다.")
    if not math.isfinite(accrual_rate) or accrual_rate <= 0:
        raise ValueError("accrual_rate는 유한한 양수여야 합니다.")
    if not math.isfinite(followup) or followup < 0:
        raise ValueError("followup은 유한한 0 이상 수여야 합니다.")
    # 상한 방식은 입력한 α·β 자체를 상한으로 사용한다.
    if selection_rule == "r_style":
        if eps_alpha is None or eps_beta is None or not all(
            math.isfinite(value) and value > 0 for value in (eps_alpha, eps_beta)
        ):
            raise ValueError("목표 근접 방식의 eps_alpha와 eps_beta는 유한한 양수여야 합니다.")
    if distribution not in SUPPORTED_DISTRIBUTIONS:
        raise ValueError(f"distribution은 {SUPPORTED_DISTRIBUTIONS} 중 하나여야 합니다.")
    if not math.isfinite(weibull_shape) or weibull_shape <= 0:
        raise ValueError("weibull_shape은 유한한 양수여야 합니다.")
    # Gamma와 Lognormal은 중앙값 외에도 모양 파라미터가 필요하다.
    if not math.isfinite(gamma_shape) or gamma_shape <= 0:
        raise ValueError("gamma_shape는 유한한 양수여야 합니다.")
    if not math.isfinite(lognormal_sigma) or lognormal_sigma <= 0:
        raise ValueError("lognormal_sigma는 유한한 양수여야 합니다.")
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("dtype은 torch.float32 또는 torch.float64여야 합니다.")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 요청했지만 현재 환경에서 사용할 수 없습니다.")


def _candidate(index, n1, n_values, lambda1, lambda2, h0, h1, error, eligible, selection_rule):
    i, j, k = index
    alpha_hat = float(h0["phat"][index])
    power_hat = float(h1["phat"][index])
    return {
        "n1": int(n1),
        "n": int(n_values[i]),
        "stage2_additional": int(n_values[i] - n1),
        "lambda1": float(lambda1[j]),
        "lambda2": float(lambda2[k]),
        "alphahat": alpha_hat,
        "betahat": 1.0 - power_hat,
        "powerhat": power_hat,
        "PET0": float(h0["earlystop"][index]),
        "PET1": float(h1["earlystop"][index]),
        "EN": float(h0["mpts"][index]),
        "EN1": float(h1["mpts"][index]),
        "mean_trial_time": float(h0["mtrial"][index]),
        "mean_trial_time1": float(h1["mtrial"][index]),
        "error_distance": float(error[index]),
        "meets_eps" if selection_rule == "r_style" else "meets_upper_bounds": bool(eligible[index]),
        "rejection_count0": int(h0["rejection_count"][index]),
        "rejection_count1": int(h1["rejection_count"][index]),
    }


def _sort_key(candidate, objective):
    fixed = (candidate["n1"], candidate["n"], candidate["lambda1"], candidate["lambda2"])
    if objective == "closest_error":
        return (candidate["error_distance"], candidate["EN"], candidate["mean_trial_time"], *fixed)
    if objective == "minimum_EN":
        return (candidate["EN"], candidate["error_distance"], candidate["mean_trial_time"], *fixed)
    raise ValueError(f"지원하지 않는 추천 기준: {objective}")


def _local_top_indices(feasible, error, h0, n_values, lambda1, lambda2, objective, top_k):
    flat = np.flatnonzero(feasible.ravel())
    if flat.size == 0:
        return []
    indices = np.unravel_index(flat, feasible.shape)
    i, j, k = indices
    n_key = np.asarray(n_values)[i]
    l1_key, l2_key = np.asarray(lambda1)[j], np.asarray(lambda2)[k]
    error_key = error[indices]
    en_key = h0["mpts"][indices]
    time_key = h0["mtrial"][indices]
    if objective == "closest_error":
        order = np.lexsort((l2_key, l1_key, n_key, time_key, en_key, error_key))
    elif objective == "minimum_EN":
        order = np.lexsort((l2_key, l1_key, n_key, time_key, error_key, en_key))
    else:
        raise ValueError(f"지원하지 않는 추천 기준: {objective}")
    chosen = flat[order[:top_k]]
    return list(zip(*np.unravel_index(chosen, feasible.shape), strict=True))


def r_style_local_index(error):
    """n1별 오류거리 최소 후보를 열 우선 순서로 하나 고른다.

    두 임계값의 동률 순서는 lambda2, lambda1, n 순이다.
    """
    return np.unravel_index(int(np.argmin(error.ravel(order="F"))), error.shape, order="F")


def search_mett_design(
    *,
    alpha: float,
    beta: float,
    M: int,
    median_null: float,
    median_alt: float,
    accrual_rate: float,
    followup: float,
    nsim: int,
    eps_alpha: float | None = None,
    eps_beta: float | None = None,
    n1_start: int = 3,
    n1_end: int | None = None,
    n_step: int = 1,
    lambda1_min: float | None = None,
    lambda1_max: float | None = None,
    lambda1_step: float = 0.1,
    lambda2_min: float | None = None,
    lambda2_max: float | None = None,
    lambda2_step: float = 0.1,
    distribution: str = "exponential",
    weibull_shape: float = 2.0,
    gamma_shape: float = 2.0,
    lognormal_sigma: float = 0.5,
    top_k: int = 10,
    seed: int = 840130,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
    progress_callback: Callable[[int, int], None] | None = None,
    selection_rule: str,
) -> dict[str, object]:
    """전체 후보 평가 후 목표 근접 또는 단측 상한 방식으로 설계를 선택한다.

    ``M``과 ``n``은 총 표본 수이며 ``stage2_additional``만 2단계 추가
    환자 수다. 반환값은 Streamlit에서 바로 표와 요약으로 표시할 수 있는
    기본 Python 자료형으로 구성된다.
    환자자료 생성은 항상 CPU에서 수행하고 ``device``는 이후 계산 장치만 지정한다.
    """
    n1_end = M - 1 if n1_end is None else n1_end
    if selection_rule not in ("r_style", "upper_bound_en"):
        raise ValueError("selection_rule은 r_style 또는 upper_bound_en이어야 합니다.")
    distribution = distribution.strip().lower()
    _validate_search_inputs(
        alpha, beta, M, median_null, median_alt, accrual_rate, followup, nsim,
        eps_alpha, eps_beta, n1_start, n1_end, n_step, top_k, distribution,
        weibull_shape, gamma_shape, lognormal_sigma, device, dtype, selection_rule,
    )

    lambda1 = make_float_grid(
        median_null if lambda1_min is None else lambda1_min,
        median_alt if lambda1_max is None else lambda1_max,
        lambda1_step,
    )
    lambda2 = make_float_grid(
        median_null if lambda2_min is None else lambda2_min,
        median_alt if lambda2_max is None else lambda2_max,
        lambda2_step,
    )
    n1_values = list(range(n1_start, n1_end + 1))
    ranked = []
    local_winners = []
    evaluated_count = eligible_count = 0
    closest_overall = None

    for position, n1 in enumerate(n1_values, start=1):
        # 같은 n1의 후보만 자료를 공유한다. CPU에서 H0, H1 순서로 생성한다.
        generator = torch.Generator(device="cpu").manual_seed(seed + position)
        n_values = list(range(n1 + 1, M + 1, n_step))
        simulation_settings = {
            "lambda1_grid": lambda1,
            "lambda2_grid": lambda2,
            "n1": n1,
            "n_grid": n_values,
            "accrual_rate": accrual_rate,
            "FUP": followup,
            "nsim": nsim,
            "distribution": distribution,
            "weibull_shape": weibull_shape,
            "gamma_shape": gamma_shape,
            "lognormal_sigma": lognormal_sigma,
            "device": device,
            "dtype": dtype,
            "generator": generator,
        }
        h0 = batched_opres(mu_true=median_null, **simulation_settings)
        h1 = batched_opres(mu_true=median_alt, **simulation_settings)

        alpha_hat = h0["phat"]
        beta_hat = 1.0 - h1["phat"]
        error = (alpha_hat - alpha) ** 2 + (beta_hat - beta) ** 2
        evaluated_count += int(error.size)
        if selection_rule == "r_style":
            # n1별 오류거리 최소 후보를 먼저 고른다. 탈락 시 차순위로 대체하지 않는다.
            feasible = eps_feasible_mask(
                h0["rejection_count"], h1["rejection_count"],
                alpha=alpha, beta=beta, eps_alpha=eps_alpha, eps_beta=eps_beta, nsim=nsim,
            )
            local_winners.append(_candidate(r_style_local_index(error), n1, n_values,
                lambda1, lambda2, h0, h1, error, feasible, selection_rule))
            # 추천 후보가 없을 때 보여 줄 진단값이다. 추천으로 사용하지 않는다.
            diagnostic_index = _local_top_indices(
                error == np.min(error), error, h0, n_values, lambda1, lambda2,
                "closest_error", 1,
            )[0]
            diagnostic = _candidate(diagnostic_index, n1, n_values, lambda1,
                lambda2, h0, h1, error, feasible, selection_rule)
            if closest_overall is None or _sort_key(diagnostic, "closest_error") < _sort_key(
                closest_overall, "closest_error"
            ):
                closest_overall = diagnostic
        else:
            upper_feasible = upper_bound_feasible_mask(
                h0["rejection_count"], h1["rejection_count"],
                alpha=alpha, beta=beta, nsim=nsim,
            )
            eligible_count += int(upper_feasible.sum())
            indices = _local_top_indices(
                upper_feasible, error, h0, n_values, lambda1, lambda2,
                "minimum_EN", top_k,
            )
            local = [_candidate(index, n1, n_values, lambda1, lambda2,
                     h0, h1, error, upper_feasible, selection_rule) for index in indices]
            ranked = sorted(
                ranked + local,
                key=lambda row: _sort_key(row, "minimum_EN"),
            )[:top_k]

        if progress_callback is not None:
            progress_callback(position, len(n1_values))

    if selection_rule == "r_style":
        eligible_count = sum(row["meets_eps"] for row in local_winners)
        ranked = sorted((row for row in local_winners if row["meets_eps"]),
            key=lambda row: (row["EN"], row["n1"]))[:top_k]
    status = "ok" if ranked else "no_feasible_design"
    return {
        "status": status,
        "recommendation": ranked[0] if ranked else None,
        "candidates": ranked,
        "diagnostic_closest": closest_overall,
        "counts": {"evaluated": evaluated_count, "selection_eligible": eligible_count},
        "settings": {
            "distribution": distribution,
            "weibull_shape": weibull_shape,
            "gamma_shape": gamma_shape,
            "lognormal_sigma": lognormal_sigma,
            "nsim": nsim,
            "seed": seed,
            "device": str(torch.device(device)),
            "sampling_device": "cpu",
            "dtype": str(dtype).removeprefix("torch."),
            "crn_scope": "within_n1",
            "selection_rule": selection_rule,
            "lambda1_grid_size": len(lambda1),
            "lambda2_grid_size": len(lambda2),
            "n1_grid_size": len(n1_values),
        },
    }
